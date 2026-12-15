"""Calibrated 0-100 risk scorer with reasons (Project Report v3.0, sections 6.5-6.6 and 8.1).

What the ``fraud_score`` and ``explain_transaction`` tools return for one transaction:

* ``score``: 100 x the isotonic-calibrated probability, rounded to one decimal and capped at
  1-99 (the calibrator's plateaus at exactly 0 and 1 would claim certainty), and the displayed
  probability, capped at "<1%" and ">99%";
* ``band``: High / Medium / Low from the frozen validation-month thresholds;
* ``model_version``: registry entry (or model-file hash) of the model that scored it;
* ``novelty_flags``: shown next to the score, not part of it;
* ``reasons``: the top 5 reason families (TreeSHAP, log-odds) worded by the fixed templates;
  an anonymized family also names the anonymized signal group (the NaN block of its columns)
  that contributed most, e.g. "V279-V321", with no invented meaning.

Two ways to get features:
* ``score_transaction(row, history)``: online, from the transaction and its proxy entity's
  earlier transactions (an ``EntityStore``); unit-tested to equal the batch values;
* ``score_cached(transaction_ids)``: from the Phase 2 feature cache (labelled period).
"""
from __future__ import annotations

import hashlib
import json
import pickle
import re
from functools import cached_property
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from finguard import config
from finguard.explain import reasons as R
from finguard.features.novelty import FLAG_TEXT, FLAGS, novelty_flags
from finguard.models.calibration import display_probability

ART = Path(config.ROOT / "artifacts" / "phase2")
DISCLAIMER = "Flagged for review, not a finding of fraud."


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _num(col: str) -> int:
    m = re.search(r"(\d+)", col)
    return int(m.group(1)) if m else 0


def served_bundle(art_dir: Path = ART) -> Path:
    """The bundle of the registry's champion.

    A champion packaged outside Phase 2 (a promoted challenger) has its own ``bundle_file``; every other
    champion is served from ``artifacts/phase2/model_bundle.pkl``. Promotion and rollback therefore switch
    the served model without writing any bundle. An explicit ``art_dir`` always means its model_bundle.pkl."""
    default = Path(art_dir) / "model_bundle.pkl"
    reg = Path(config.ROOT / "artifacts" / "registry.json")
    if Path(art_dir) != ART or not reg.exists():
        return default
    r = json.loads(reg.read_text(encoding="utf-8"))
    entry = next((m for m in r.get("models", []) if m["model_id"] == r.get("aliases", {}).get("champion")), {})
    if not entry.get("bundle_file"):
        return default
    path = Path(config.ROOT / entry["bundle_file"])
    if not path.exists():
        raise FileNotFoundError(f"the champion {entry['model_id']} is served from {entry['bundle_file']}, which is missing")
    return path


class Scorer:
    def __init__(self, art_dir: Path = ART, bundle_path: Path | None = None):
        self.bundle_path = Path(bundle_path) if bundle_path else served_bundle(art_dir)
        with open(self.bundle_path, "rb") as f:
            b = pickle.load(f)
        self.builder, self.iso, self.bands = b["builder"], b["isotonic"], b["bands"]
        self.columns = b["columns"]["columns"]
        self.codes_as = b.get("codes_as", "numeric")
        lh = b.get("label_history") or {}
        self.label_delay_days = lh.get("delay_days")                     # label-history models (finguard.challenger)
        self.labels_used = None
        # label-history inputs explain as proxy-entity history (their reason family)
        self._family_columns = [f"entity_{c}" if c.startswith("lab_") else c for c in self.columns]
        self.model_path = Path(config.ROOT / b["model_file"])
        self.booster = lgb.Booster(model_file=str(self.model_path))
        self.model_sha = _sha(self.model_path)[:12]
        self.model_version = self._registry_version() or f"lgbm_{b['codes_as']}@{self.model_sha}"
        self._block_of = {c: k for k, cols in enumerate(self.builder.blocks_) for c in cols}

    def _registry_version(self) -> str | None:
        reg = Path(config.ROOT / "artifacts" / "registry.json")
        if not reg.exists():
            return None
        r = json.loads(reg.read_text(encoding="utf-8"))
        for m in r.get("models", []):
            if m.get("model_sha256", "")[:12] == self.model_sha:
                aliases = [a for a, mid in r.get("aliases", {}).items() if mid == m["model_id"]]
                return m["model_id"] + (f" ({', '.join(aliases)})" if aliases else "")
        return None

    # ------------------------------------------------------------------ core
    def _matrix(self, feats: pd.DataFrame) -> np.ndarray:
        return feats[self.columns].to_numpy(dtype="float32")

    def score_features(self, feats: pd.DataFrame) -> pd.DataFrame:
        raw = self.booster.predict(self._matrix(feats), raw_score=True)
        p = self.iso.predict(raw)
        # isotonic plateaus reach exactly 0 and 1; certainty is never shown, so the score is capped at 1-99
        return pd.DataFrame({"raw_score": raw, "probability": p, "score": np.round(100 * np.clip(p, 0.01, 0.99), 1),
                             "probability_displayed": [display_probability(v) for v in p],
                             "band": self.bands.assign(raw)}, index=feats.index)

    def signal_group(self, contrib: np.ndarray, family: str) -> str | None:
        """Name the anonymized signal group (NaN block) that contributed most within a family."""
        cols = [(c, v) for c, v in zip(self._family_columns, contrib) if R.family(c) == family]
        if not cols:
            return None
        top = max(cols, key=lambda cv: cv[1])[0]
        block = self._block_of.get(top.rstrip("n") if top.endswith("n") and top[:-1] in self._block_of else top)
        if block is None:
            return top
        members = sorted((c for c, _ in cols if self._block_of.get(c.rstrip("n") if c.endswith("n") else c) == block), key=_num)
        return members[0] if len(members) == 1 else f"{members[0]}-{members[-1]}"

    def explain_features(self, feats: pd.DataFrame, k: int = 5) -> list[list[dict]]:
        X = self._matrix(feats)
        contrib = self.booster.predict(X, pred_contrib=True)
        fam = R.family_matrix(contrib, self._family_columns)
        readable = R.decode(feats[self.columns].reset_index(drop=True), self.builder)
        out = []
        for i in range(len(feats)):
            row = fam.iloc[i]
            pos = row[row > 0].sort_values(ascending=False).head(k)
            items = []
            for f, v in pos.items():
                text = R.render(f, readable.iloc[i])
                group = self.signal_group(contrib[i, :-1], f) if f in R.ANONYMIZED else None
                if group:
                    text = f"{text[:-1]}; largest contribution from anonymized signal group {group}."
                items.append({"family": f, "label": R.FAMILY_LABEL[f], "anonymized": f in R.ANONYMIZED,
                              "checkable": f not in R.ANONYMIZED, "contribution_log_odds": round(float(v), 3),
                              "signal_group": group, "text": text})
            out.append(items)
        return out

    def _result(self, scored: pd.Series, reasons: list[dict], flags: pd.Series | None, tid) -> dict:
        nf = []
        if flags is not None:
            for f in FLAGS:
                v = flags.get(f)
                nf.append({"flag": f, "on": None if pd.isna(v) else bool(v), "rule": FLAG_TEXT[f]})
        return {"transaction_id": None if tid is None else int(tid), "score": float(scored["score"]),
                "probability_displayed": scored["probability_displayed"], "band": scored["band"],
                "model_version": self.model_version, "novelty_flags": nf, "reasons": reasons,
                "notes": [DISCLAIMER, "Reasons explain the model's score, not the cause of fraud.",
                          "Proxy entity = card1 + addr1 + first-seen day: a heuristic grouping, not a customer."]}

    # ------------------------------------------------------------------ online path
    def score_transaction(self, row: pd.DataFrame, history: pd.DataFrame, explain: bool = True) -> dict:
        """Score one transaction (a one-row frame in the interim schema) given its proxy entity's history."""
        frame = pd.concat([history, row]) if len(history) else row
        if frame.index.has_duplicates:
            frame = frame.reset_index(drop=True)
            target = frame.index[-len(row):]
        else:
            target = row.index
        # the history's label column (label-history models) is not a model input
        feats = self.builder.transform(frame.drop(columns=["label"], errors="ignore")).loc[target]
        if self.label_delay_days:
            feats = self._with_labels(feats, row, history)
        flags = novelty_flags(frame).loc[target]
        scored = self.score_features(feats)
        reasons = self.explain_features(feats)[0] if explain else []
        tid = row[config.KEY].iloc[0] if config.KEY in row else None
        return self._result(scored.iloc[0], reasons, flags.iloc[0], tid)

    def _with_labels(self, feats: pd.DataFrame, row: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
        """Label-history inputs of ``row`` from its entity's earlier transactions (``finguard.batch.label_view``):
        ground truth where the history carries it (``label`` or ``isFraud``), else the analyst's latest
        decision; only transactions at least ``label_delay_days`` older count."""
        from finguard import batch
        h = history.reindex(columns=batch.HISTORY_COLUMNS).reset_index(drop=True)
        if batch.LABEL in history:
            h[batch.LABEL] = history[batch.LABEL].astype("Int8").to_numpy()
        elif config.TARGET in history:
            h[batch.LABEL] = history[config.TARGET].astype("Int8").to_numpy()
        else:
            h[batch.LABEL] = pd.array([pd.NA] * len(h), dtype="Int8")
        r = row.reindex(columns=batch.HISTORY_COLUMNS).reset_index(drop=True)
        lab, self.labels_used = batch.label_view(h, r, self.label_delay_days, batch.feedback_labels())
        feats = feats.copy()
        for c in lab.columns:
            feats[c] = lab[c].to_numpy(dtype="float32")
        return feats

    def test_predictions(self) -> dict:
        """Saved validation and test predictions of the served model (the API's alert queue)."""
        from finguard import phase2
        man = self.bundle_path.parent / "manifest.json"
        if self.bundle_path.name != "model_bundle.pkl" and man.exists():
            run = json.loads(man.read_text(encoding="utf-8"))["experiment_run"]
            with np.load(config.ROOT / "artifacts" / "experiments" / run / "preds.npz") as z:
                return {k: z[k] for k in z.files}
        return phase2.load_preds(self.model_path.parent.name)

    @cached_property
    def _label_cache(self) -> np.ndarray:
        """Label-history inputs of every labelled transaction (the training definition, whole table)."""
        from finguard import experiments
        from finguard.data.ingest import load_table
        return experiments.label_history(load_table("train"), self.label_delay_days).to_numpy(dtype="float32")

    # ------------------------------------------------------------------ cached path (labelled period)
    @cached_property
    def _cache(self):
        from finguard.models import dataset
        fs = dataset.load("main", "numeric")
        return fs, pd.Series(np.arange(len(fs.transaction_id)), index=fs.transaction_id)

    def score_cached(self, transaction_ids, explain: bool = True) -> list[dict]:
        fs, pos = self._cache
        rows = pos.reindex(list(transaction_ids))
        if rows.isna().any():
            raise KeyError(f"not in the labelled feature cache: {list(rows[rows.isna()].index)}")
        idx = rows.to_numpy(dtype=int)
        feats = pd.DataFrame(np.asarray(fs.X[idx]), columns=fs.columns)
        if self.label_delay_days:
            from finguard import experiments
            lab = self._label_cache[idx]
            for j, c in enumerate(["lab_known_txn", "lab_known_fraud", "lab_fraud_share", "lab_days_since_fraud"]):
                feats[c] = lab[:, j]
        scored = self.score_features(feats)
        reasons = self.explain_features(feats) if explain else [[] for _ in idx]
        return [self._result(scored.iloc[i], reasons[i], None, fs.transaction_id[j]) for i, j in enumerate(idx)]
