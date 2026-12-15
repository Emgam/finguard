"""Batch scoring of new transactions with the champion, point-in-time entity history (Phase C).

    python -m finguard.batch init-history                 # once: history = the labelled period (days 0-181)
    python -m finguard.batch score --transactions data/raw/test_transaction.csv \\
                                   --identity data/raw/test_identity.csv --out reports/inference
    python -m finguard.batch status                       # what the history holds
    python -m finguard.batch verify                       # the labelled test month through this path vs the saved predictions

What a batch goes through:

1. **Schema**: the Kaggle transaction (and optional identity) layout; ``isFraud``, if present, is dropped
   before anything else (labels are never used to score). Identity columns ``id-XX`` are renamed
   ``id_XX``; a batch without an identity file is scored with every identity field missing, as the model
   saw for 77% of training transactions. TransactionIDs must be unique and not already in the history.
2. **Features**: the champion's own fitted ``FeatureBuilder`` (from the serving bundle). Every feature
   is computed from the row itself, except the eight proxy-entity features: those are computed over the
   history plus the batch, so each transaction sees only EARLIER transactions of its proxy entity (by
   TransactionDT, then file order), from earlier batches or earlier in the same batch. Unseen categories
   take the builder's "other" level; a row without card1, addr1 or D1 has no entity and gets NaN entity
   features, as in training.
3. **Score**: raw LightGBM score -> isotonic probability -> 1-99 score -> High / Medium / Low band
   (``finguard.models.bundle.apply``, the serving bundle fitted on the validation month).
4. **Reasons**: TreeSHAP reason families (log-odds) for every High and Medium transaction.
5. **Outputs**: ``<out>/<run_id>/predictions.csv.gz`` and ``metadata.json`` (model and bundle SHA-256,
   input SHA-256, history before and after, band shares, timings). Nothing is labelled: these are
   scores and distributions, not performance.
6. **History update** (after the outputs are written, so a batch never sees itself or a later batch):
   the batch's entity columns are appended to ``data/inference/history/``. A batch is appended once
   (its input SHA-256 is recorded); ``--no-update`` scores without changing the history.

The history keeps nine columns per transaction (ID, time, card1, addr1, D1, amount, device, purchaser
email, and the label for the labelled period only), about 40 MB per million transactions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from finguard import config
from finguard.data import ingest
from finguard.features.build import ENTITY_FEATURES, entity_features_for
from finguard.features.proxy_entity import build_proxy_entity
from finguard.models import bundle as B

HISTORY_DIR = Path(config.ROOT / "data" / "inference" / "history")
HISTORY_COLUMNS = [config.KEY, config.TIME, "card1", "addr1", "D1", "TransactionAmt", "DeviceInfo", "P_emaildomain"]
LABEL = "label"                                   # isFraud for the labelled period, empty for scored batches
CHUNK = 100_000
TOP_REASONS = 3


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def log(*a) -> None:
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# --------------------------------------------------------------------------- history
class HistoryStore:
    """Entity-relevant columns of every transaction seen so far (append-only)."""

    def __init__(self, directory: Path = HISTORY_DIR):
        self.dir = Path(directory)
        self.table_path = self.dir / "history.csv.gz"
        self.manifest_path = self.dir / "manifest.json"

    def exists(self) -> bool:
        return self.table_path.exists() and self.manifest_path.exists()

    @property
    def manifest(self) -> dict:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def load(self) -> pd.DataFrame:
        if not self.exists():
            raise FileNotFoundError(f"no history in {self.dir}: python -m finguard.batch init-history")
        return pd.read_csv(self.table_path, dtype=ingest._dtype_map(HISTORY_COLUMNS) | {LABEL: "Int8"})   # the ingest dtypes

    def _write(self, table: pd.DataFrame, manifest: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.table_path.with_suffix(".tmp.gz")
        table.to_csv(tmp, index=False, compression="gzip")
        tmp.replace(self.table_path)
        mtmp = self.manifest_path.with_suffix(".tmp")
        mtmp.write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
        mtmp.replace(self.manifest_path)

    def init_from_labelled(self, table: pd.DataFrame | None = None, origin: float | None = None, replace: bool = False) -> dict:
        """Start the history from the labelled period (the interim train table, days 0-181)."""
        if self.exists() and not replace:
            raise FileExistsError(f"{self.dir} already holds a history (use --replace to start again)")
        table = ingest.load_table("train") if table is None else table
        if origin is None:
            man = json.loads((Path(config.INTERIM_DIR) / "manifest.json").read_text(encoding="utf-8"))
            origin = float(man["time_origin_seconds"])
        h = table[HISTORY_COLUMNS].copy()
        h[LABEL] = table[config.TARGET].astype("Int8") if config.TARGET in table else pd.array([pd.NA] * len(table), dtype="Int8")
        manifest = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "time_origin_seconds": origin, "rows": int(len(h)),
                    "max_time": float(h[config.TIME].max()), "labelled_rows": int(h[LABEL].notna().sum()),
                    "batches": [{"source": "labelled period (interim train table)", "rows": int(len(h)),
                                 "first_time": float(h[config.TIME].min()), "last_time": float(h[config.TIME].max())}]}
        self._write(h, manifest)
        return manifest

    def append(self, batch: pd.DataFrame, run_id: str, input_sha: str) -> dict:
        man = self.manifest
        if any(b.get("input_sha256") == input_sha for b in man["batches"]):
            raise ValueError(f"this input (sha256 {input_sha[:12]}...) is already in the history")
        h = self.load()
        add = batch[HISTORY_COLUMNS].copy()
        add[LABEL] = pd.array([pd.NA] * len(add), dtype="Int8")
        table = pd.concat([h, add], ignore_index=True)
        man["batches"].append({"run_id": run_id, "input_sha256": input_sha, "rows": int(len(add)),
                               "first_time": float(add[config.TIME].min()), "last_time": float(add[config.TIME].max())})
        man |= {"rows": int(len(table)), "max_time": float(table[config.TIME].max()), "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
        self._write(table, man)
        return man


class OnlineHistory:
    """The history store indexed by proxy entity, for scoring one transaction at a time (the API).

    Loaded once; ``rows_for`` returns the entity's transactions earlier than the scored one, with their
    labels. Single requests are not appended: the history grows through batch runs (``score``)."""

    def __init__(self, store: HistoryStore | None = None):
        self.store = store or HistoryStore()
        self.table = self.store.load()
        self.manifest = self.store.manifest
        key = build_proxy_entity(self.table)
        self._groups = pd.Series(np.arange(len(self.table))).groupby(key.to_numpy(dtype=object), dropna=True).apply(np.asarray).to_dict()
        self._time = self.table[config.TIME].to_numpy(dtype="float64")

    def rows_for(self, row: pd.DataFrame) -> pd.DataFrame:
        key = build_proxy_entity(row).iloc[0]
        if pd.isna(key) or key not in self._groups:
            return self.table.iloc[[]]
        idx = self._groups[key]
        tid = row[config.KEY].iloc[0] if config.KEY in row else None
        keep = (self._time[idx] <= float(row[config.TIME].iloc[0])) & (self.table[config.KEY].to_numpy()[idx] != tid)
        return self.table.iloc[idx[keep]]

    def row_frame(self, fields: dict) -> pd.DataFrame:
        """One transaction in the interim layout from its Kaggle fields (missing fields are missing values)."""
        txn, ident = expected_columns()
        unknown = [k for k in fields if k not in txn and k not in ident and k.replace("-", "_") not in ident]
        if unknown:
            raise ValueError(f"unknown field(s): {unknown[:5]}")
        for k in (config.KEY, config.TIME, "TransactionAmt"):
            if fields.get(k) is None:
                raise ValueError(f"{k} is required")
        if float(fields["TransactionAmt"]) <= 0:
            raise ValueError("TransactionAmt must be positive")
        clean = {k.replace("-", "_") if k.startswith("id-") else k: v for k, v in fields.items()}
        dt = ingest._dtype_map(txn + ident)
        frame = pd.DataFrame({c: pd.Series([clean.get(c)], dtype=dt[c] if dt[c] != "str" else "object") for c in txn + ident})
        frame[config.KEY] = frame[config.KEY].astype("int64")
        frame["has_identity"] = np.int8(any(clean.get(c) is not None for c in ident))
        return ingest.add_time_index(frame, self.manifest["time_origin_seconds"])


# --------------------------------------------------------------------------- reading a batch
def _schema_check(df: pd.DataFrame, expected: list[str], what: str) -> list[str]:
    missing = [c for c in expected if c not in df.columns]
    extra = [c for c in df.columns if c not in expected]
    if missing:
        raise ValueError(f"{what}: {len(missing)} expected column(s) missing, e.g. {missing[:5]}")
    return extra


def expected_columns() -> tuple[list[str], list[str]]:
    """Transaction and identity columns of the Kaggle layout (from the interim train table's header)."""
    cols = list(ingest.load_table("train").columns) if (Path(config.INTERIM_DIR) / "manifest.json").exists() else None
    if cols is None:
        raise FileNotFoundError("data/interim is needed for the column layout: python -m finguard.data.ingest")
    ident = [c for c in cols if c.startswith("id_")] + ["DeviceType", "DeviceInfo"]
    derived = {"has_identity", "day", "rel_hour", "rel_weekday", config.TARGET}
    txn = [c for c in cols if c not in derived and c not in ident]
    return txn, ident


def read_batch(transactions: Path, identity: Path | None, origin: float) -> tuple[pd.DataFrame, dict]:
    """Kaggle-layout CSVs -> the interim layout (joined identity, time index); labels dropped."""
    header = pd.read_csv(transactions, nrows=0).columns.tolist()
    txn = pd.read_csv(transactions, dtype=ingest._dtype_map(header))
    report = {"transactions": {"path": str(transactions), "rows": int(len(txn)), "columns": int(txn.shape[1])}}
    if config.TARGET in txn:
        txn = txn.drop(columns=[config.TARGET])
        report["label_column_dropped"] = True
    exp_txn, exp_id = expected_columns()
    extra = _schema_check(txn, exp_txn, "transactions")
    if extra:
        raise ValueError(f"transactions: unexpected column(s) {extra[:5]}")
    if not txn[config.KEY].is_unique:
        raise ValueError("transactions: TransactionID is not unique")
    if txn[config.TIME].isna().any() or (txn["TransactionAmt"] <= 0).any():
        raise ValueError("transactions: TransactionDT missing or TransactionAmt not positive")
    if identity is not None:
        ih = pd.read_csv(identity, nrows=0).columns.tolist()
        ident, renamed = ingest.normalize_identity_columns(pd.read_csv(identity, dtype=ingest._dtype_map(ih)))
        _schema_check(ident, [config.KEY] + exp_id, "identity")
        report["identity"] = {"path": str(identity), "rows": int(len(ident)), "renamed_columns": len(renamed)}
    else:
        ident = pd.DataFrame({config.KEY: pd.Series([], dtype="int64"), **{c: pd.Series([], dtype="object") for c in exp_id}})
        report["identity"] = None
    df = ingest.join_transaction_identity(txn, ident[[config.KEY] + exp_id])
    df = ingest.add_time_index(df, origin)
    report["has_identity_share"] = float(df["has_identity"].mean())
    return df, report


# --------------------------------------------------------------------------- scoring
def entity_view(history: pd.DataFrame, batch: pd.DataFrame) -> pd.DataFrame:
    """Entity features and point-in-time status of the batch rows, from history + batch.

    Rows are ordered by TransactionDT, then file order (history first), exactly as in training,
    so a row sees only earlier transactions of its proxy entity."""
    frame = pd.concat([history[HISTORY_COLUMNS], batch[HISTORY_COLUMNS]], ignore_index=True)
    ent = entity_features_for(frame).iloc[len(history):].reset_index(drop=True)
    key = build_proxy_entity(frame)
    hkey = key.iloc[:len(history)].to_numpy(dtype=object)
    fraud = (history[LABEL].fillna(0).astype(int) == 1).to_numpy() if LABEL in history else np.zeros(len(history), bool)
    fraud_times = pd.Series(history[config.TIME].to_numpy()[fraud]).groupby(pd.Series(hkey[fraud], dtype=object)).min()
    bkey = key.iloc[len(history):].reset_index(drop=True)
    first_fraud = bkey.map(fraud_times).to_numpy(dtype="float64")
    t = batch[config.TIME].to_numpy(dtype="float64")
    ent["entity_key_missing"] = bkey.isna().to_numpy()
    ent["entity_had_fraud_label"] = np.where(bkey.isna(), False, first_fraud < t)
    ent.index = batch.index
    return ent


def feedback_labels(path: Path | None = None) -> dict[int, int]:
    """Analyst decisions as labels, latest decision per transaction: confirmed_fraud -> 1,
    false_positive -> 0; inconclusive and undecided cases give nothing. Read-only."""
    import sqlite3
    from finguard.agents.case_store import CASE_DIR
    path = Path(path or CASE_DIR / "case_store.sqlite")
    if not path.exists():
        return {}
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        rows = db.execute("SELECT c.transaction_id, d.decision FROM decisions d JOIN cases c ON c.case_id = d.case_id "
                          "WHERE c.transaction_id IS NOT NULL ORDER BY d.decided_at, d.rowid").fetchall()
    out: dict[int, int] = {}
    for tid, decision in rows:                                  # later decisions overwrite earlier ones
        if decision == "confirmed_fraud":
            out[int(tid)] = 1
        elif decision == "false_positive":
            out[int(tid)] = 0
        elif decision == "inconclusive":
            out.pop(int(tid), None)
    return out


def label_view(history: pd.DataFrame, batch: pd.DataFrame, delay_days: int, feedback: dict[int, int] | None = None) -> tuple[pd.DataFrame, dict]:
    """Label-history features of the batch rows (``experiments.label_history``) from history + batch.

    Label policy: a transaction counts as fraud once fraud is confirmed: the ground-truth label of the
    labelled period, or for a scored transaction without one an analyst's ``confirmed_fraud`` decision.
    Everything else counts as not fraud, as in training (a transaction without a chargeback is
    legitimate). Only transactions at least ``delay_days`` older than the scored one are used, so the
    batch's own transactions never feed each other within the delay."""
    from finguard import experiments as X
    feedback = feedback or {}
    lab = history[LABEL].astype("Float64") if LABEL in history else pd.Series(np.nan, index=history.index, dtype="Float64")
    fb = history[config.KEY].map(feedback).astype("Float64")
    use_fb = lab.isna() & fb.notna()
    y_hist = lab.where(~use_fb, fb).fillna(0).to_numpy(dtype="float64")
    table = pd.concat([history[HISTORY_COLUMNS], batch[HISTORY_COLUMNS]], ignore_index=True)
    table[config.TARGET] = np.r_[y_hist, np.zeros(len(batch))]
    feats = X.label_history(table, delay_days=delay_days).iloc[len(history):]
    feats.index = batch.index
    used = {"ground_truth_labels": int(lab.notna().sum()), "ground_truth_frauds": int((lab == 1).sum()),
            "analyst_labels_used": int(use_fb.sum()), "analyst_confirmed_fraud_used": int((use_fb & (fb == 1)).sum()),
            "delay_days": delay_days}
    return feats, used


def _reasons(booster, X: np.ndarray, columns: list[str]) -> list[list[tuple[str, float]]]:
    from finguard.explain import reasons as R
    contrib = booster.predict(X, pred_contrib=True)
    fam = R.family_matrix(contrib, [f"entity_{c}" if c.startswith("lab_") else c for c in columns])
    out = []
    for i in range(len(fam)):
        row = fam.iloc[i]
        top = row[row > 0].sort_values(ascending=False).head(TOP_REASONS)
        out.append([(R.FAMILY_LABEL.get(f, f), round(float(v), 3)) for f, v in top.items()])
    return out


def score_frame(scorer, batch: pd.DataFrame, history: pd.DataFrame, chunk: int = CHUNK, explain: bool = True,
                feedback: dict[int, int] | None = None) -> pd.DataFrame:
    """Score a batch in the interim layout. Vectorised per chunk; entity features from history + batch;
    label-history features too when the scorer needs them (``scorer.label_delay_days``)."""
    ent = entity_view(history, batch)
    delay = getattr(scorer, "label_delay_days", None)
    lab, used = label_view(history, batch, delay, feedback) if delay else (None, None)
    scorer.labels_used = used
    b = {"isotonic": scorer.iso, "bands": scorer.bands}
    parts = []
    for s in range(0, len(batch), chunk):
        part = batch.iloc[s:s + chunk]
        feats = scorer.builder.transform(part)
        for c in ENTITY_FEATURES:                                   # replace the chunk-only values with history-aware ones
            feats[c] = ent.loc[part.index, c].to_numpy(dtype="float32")
        if lab is not None:
            for c in lab.columns:
                feats[c] = lab.loc[part.index, c].to_numpy(dtype="float32")
        X = feats[scorer.columns].to_numpy(dtype="float32")
        raw = scorer.booster.predict(X, raw_score=True)
        out = B.apply(b, raw)
        res = pd.DataFrame({config.KEY: part[config.KEY].to_numpy(), config.TIME: part[config.TIME].to_numpy(),
                            "day": part["day"].to_numpy(), "raw_score": raw, "probability": out["probability"],
                            "score": out["score"], "band": out["band"], "has_identity": part["has_identity"].to_numpy(),
                            "entity_key_missing": ent.loc[part.index, "entity_key_missing"].to_numpy(),
                            "entity_earlier_transactions": ent.loc[part.index, "entity_prev_txn"].to_numpy(),
                            "entity_had_fraud_label": ent.loc[part.index, "entity_had_fraud_label"].to_numpy()})
        for k in range(TOP_REASONS):
            res[f"reason_{k + 1}"] = ""
            res[f"reason_{k + 1}_log_odds"] = np.nan
        alert = np.flatnonzero(out["band"] != "Low")
        if explain and len(alert):
            for i, items in zip(alert, _reasons(scorer.booster, X[alert], scorer.columns)):
                for k, (label, v) in enumerate(items):
                    res.iat[i, res.columns.get_loc(f"reason_{k + 1}")] = label
                    res.iat[i, res.columns.get_loc(f"reason_{k + 1}_log_odds")] = v
        parts.append(res)
        log(f"scored rows {s + 1:,}-{s + len(part):,} of {len(batch):,}")
    return pd.concat(parts, ignore_index=True)


def load_scorer(model: str = "champion", art_dir: Path | None = None):
    """The served champion (``finguard.serving.Scorer``) or the registered challenger (``finguard.challenger``)."""
    if model == "challenger":
        from finguard import challenger
        return challenger.load_scorer()
    from finguard.serving.scorer import ART, Scorer
    return Scorer(art_dir or ART)                               # the registry champion's bundle


def score(transactions: Path, identity: Path | None, out_dir: Path, update_history: bool = True,
          store: HistoryStore | None = None, art_dir: Path | None = None, chunk: int = CHUNK, explain: bool = True,
          model: str = "champion") -> dict:
    from finguard import fingerprint as FP
    t0 = time.time()
    store = store or HistoryStore()
    man = store.manifest if store.exists() else None
    if man is None:
        raise FileNotFoundError(f"no history in {store.dir}: python -m finguard.batch init-history")
    input_sha = _sha256(transactions) + (_sha256(identity) if identity else "")
    input_sha = hashlib.sha256(input_sha.encode()).hexdigest()
    if any(bt.get("input_sha256") == input_sha for bt in man["batches"]):
        raise ValueError("this input was already scored and appended to the history; history rows would see themselves")
    batch, report = read_batch(transactions, identity, man["time_origin_seconds"])
    history = store.load()
    dup = np.intersect1d(batch[config.KEY].to_numpy(), history[config.KEY].to_numpy())
    if len(dup):
        raise ValueError(f"{len(dup)} TransactionID(s) already in the history, e.g. {dup[:3].tolist()}")
    late = int((batch[config.TIME] < man["max_time"]).sum())
    scorer = load_scorer(model, art_dir)
    if model != "champion" and update_history:
        raise ValueError("only the champion's runs append to the history; score a challenger with --no-update (shadow)")
    run_id = FP.new_run_id("batch" if model == "champion" else f"batch-{model}")
    log(f"{run_id}: {len(batch):,} transactions, history {len(history):,} rows, {late:,} earlier than the history's latest")
    res = score_frame(scorer, batch, history, chunk=chunk, explain=explain,
                      feedback=feedback_labels() if getattr(scorer, "label_delay_days", None) else None)
    res["model_version"] = scorer.model_version
    d = Path(out_dir) / run_id
    d.mkdir(parents=True, exist_ok=False)
    res.to_csv(d / "predictions.csv.gz", index=False, compression="gzip")
    bands = res["band"].value_counts(normalize=True).reindex(["High", "Medium", "Low"]).fillna(0)
    meta = {"run_id": run_id, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "input": report, "input_sha256": input_sha,
            "model_version": scorer.model_version, "model_file": str(scorer.model_path.relative_to(config.ROOT)),
            "model_sha256": _sha256(scorer.model_path), "model_role": model,
            "bundle_sha256": _sha256(scorer.bundle_path), "labels_used": getattr(scorer, "labels_used", None),
            "rows": int(len(res)), "days": [int(res["day"].min()), int(res["day"].max())],
            "band_share": bands.to_dict(), "planned_band_share": {"High": scorer.bands.high_share, "Medium": scorer.bands.medium_share,
                                                                   "Low": 1 - scorer.bands.high_share - scorer.bands.medium_share},
            "mean_probability": float(res["probability"].mean()), "identity_share": float(res["has_identity"].mean()),
            "entity": {"key_missing_share": float(res["entity_key_missing"].mean()),
                       "first_transaction_share": float(((res["entity_earlier_transactions"] == 0) & ~res["entity_key_missing"]).mean()),
                       "had_fraud_label_share": float(res["entity_had_fraud_label"].mean())},
            "history_before": {"rows": int(len(history)), "max_time": man["max_time"]}, "rows_earlier_than_history": late,
            "note": "unlabelled: band shares and probabilities describe the scores, not fraud-detection performance",
            "seconds": round(time.time() - t0, 1)}
    if update_history:
        after = store.append(batch, run_id, input_sha)
        meta["history_after"] = {"rows": after["rows"], "max_time": after["max_time"]}
    else:
        meta["history_after"] = "not updated (--no-update)"
    (d / "metadata.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    log(f"{run_id}: wrote {d}; bands {bands.round(4).to_dict()} in {meta['seconds']}s")
    return meta


# --------------------------------------------------------------------------- verification on the labelled test month
def verify(chunk: int = CHUNK) -> dict:
    """Score the labelled test month (days 152-181) through this path, with days 0-151 as history, and
    compare with the champion's saved predictions. Equal raw scores mean the same features, the same
    point-in-time entity history and the same model as in training."""
    from finguard import phase2
    from finguard.serving.scorer import Scorer
    table = ingest.load_table("train")
    lo, hi = config.SPLIT_DAYS["test"]
    test = table["day"].between(lo, hi).to_numpy()
    hist = table.loc[~test & (table["day"] < lo)].reset_index(drop=True)
    batch = table.loc[test].drop(columns=[config.TARGET]).reset_index(drop=True)
    h = hist[HISTORY_COLUMNS].copy()
    h[LABEL] = hist[config.TARGET].astype("Int8")
    res = score_frame(Scorer(), batch, h, chunk=chunk, explain=False)
    saved = phase2.load_preds(f"lgbm_{phase2.selected_codes()}")
    fs_ids = table[config.KEY].to_numpy()[saved["test_idx"]]
    if not np.array_equal(fs_ids, res[config.KEY].to_numpy()):
        raise AssertionError("row order differs from the saved predictions")
    diff = np.abs(res["raw_score"].to_numpy() - saved["test_raw"])
    return {"rows": int(len(res)), "max_abs_raw_difference": float(diff.max()), "identical": bool(diff.max() == 0.0),
            "bands": res["band"].value_counts().to_dict()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init-history")
    i.add_argument("--replace", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--transactions", type=Path, required=True)
    s.add_argument("--identity", type=Path, default=None)
    s.add_argument("--out", type=Path, default=Path(config.REPORTS_DIR / "inference"))
    s.add_argument("--no-update", action="store_true", help="score without appending the batch to the history")
    s.add_argument("--no-reasons", action="store_true")
    s.add_argument("--chunk", type=int, default=CHUNK)
    s.add_argument("--model", choices=["champion", "challenger"], default="champion",
                   help="challenger: shadow scoring with the registered challenger (requires --no-update)")
    sub.add_parser("status")
    sub.add_parser("verify")
    a = ap.parse_args()
    if a.cmd == "init-history":
        m = HistoryStore().init_from_labelled(replace=a.replace)
        print(f"history: {m['rows']:,} labelled transactions, latest TransactionDT {m['max_time']:.0f}")
    elif a.cmd == "score":
        m = score(a.transactions, a.identity, a.out, update_history=not a.no_update, chunk=a.chunk, explain=not a.no_reasons,
                  model=a.model)
        print(json.dumps({k: m[k] for k in ("run_id", "rows", "band_share", "history_after")}, indent=1, default=str))
    elif a.cmd == "status":
        st = HistoryStore()
        print(json.dumps(st.manifest if st.exists() else {"history": "none"}, indent=1))
    else:
        r = verify()
        print(json.dumps(r, indent=1))
        raise SystemExit(0 if r["identical"] else 1)


if __name__ == "__main__":
    main()
