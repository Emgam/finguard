"""Phase B: controlled experiments against the baseline, each with its own run ID and saved configuration.

    python -m finguard.experiments list                          # the registered experiments
    python -m finguard.experiments run transaction_only          # one training run (a new run ID every time)
    python -m finguard.experiments suite feature_groups          # every experiment of a family not run yet
    python -m finguard.experiments evaluate feature_groups       # evaluation tables for a family
    python -m finguard.experiments report                        # the cross-family selection table

Rules (the brief's sections 2 and 4):

* Every run writes ``artifacts/experiments/<run_id>/``: ``config.json`` (written before training, so a crashed
  run still documents itself), ``columns.json``, ``info.json``, ``model.txt``, ``preds.npz`` and, after
  evaluation, ``evaluation.json``. A run directory is never overwritten; rerunning makes a new run ID.
  ``reports/experiments/runs.csv`` lists every run (append-only).
* Same time split as the baseline (train days 0-120, validation 121-151, test 152-181), same seed, same
  LightGBM settings unless the experiment names what it changes. Early stopping, calibration, every
  choice between experiments use the VALIDATION month only. The test month is scored and reported, never
  used to choose; the baseline (``lgbm_numeric-v1``) is evaluated from its saved predictions, not retrained.
* Entity status is point-in-time: training-window labels and earlier transactions only (``phase2_eval``).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from finguard import config
from finguard import fingerprint as FP
from finguard import phase2 as P2
from finguard import phase2_eval as E
from finguard.evaluation import metrics as M
from finguard.models import bundle, calibration, dataset, lgbm

EXP_DIR = Path(config.ROOT / "artifacts" / "experiments")
REPORT_DIR = Path(config.REPORTS_DIR / "experiments")
KS = (0.01, 0.05, 0.10)
BASELINE = "baseline_lgbm_numeric_v1"
B = 1000                                                         # bootstrap resamples (entity blocks)


# --------------------------------------------------------------------------- feature-group registry
def column_sets(builder) -> dict[str, list[str]]:
    """The seven feature sets of the brief's section 4.2, in the model's column order.

    Groups come from ``phase2_eval.feature_sources`` (every tree input in exactly one group).
    "without identity" drops every input whose computation reads the identity table, including
    the ones outside the identity group (entity_n_devices counts DeviceInfo; n_missing,
    missing_pattern and some block flags count identity NaNs)."""
    m = E.feature_sources(builder)
    order = list(m["column"])
    group = dict(zip(m["column"], m["group"]))
    reads = dict(zip(m["column"], m["reads_identity"]))

    def pick(groups: set[str]) -> list[str]:
        return [c for c in order if group[c] in groups]
    return {
        "transaction_only": pick({"transaction"}),
        "transaction_identity": pick({"transaction", "identity"}),
        "transaction_entity": pick({"transaction", "entity"}),
        "transaction_missingness": pick({"transaction", "missingness"}),
        "full": order,
        "full_without_identity": [c for c in order if not reads[c]],
        "full_without_entity": [c for c in order if group[c] != "entity"],
    }


def overlap_report(builder) -> dict:
    """Where the groups overlap in what they read (the brief: identity vs entity features)."""
    m = E.feature_sources(builder)
    outside = m[m["reads_identity"] & (m["group"] != "identity")]
    return {"groups": m["group"].value_counts().to_dict(),
            "reads_identity_outside_identity_group": outside[["column", "group", "source"]].to_dict("records"),
            "entity_features_reading_identity": outside.loc[outside["group"] == "entity", "column"].tolist(),
            "sets": {k: len(v) for k, v in column_sets(builder).items()}}


# --------------------------------------------------------------------------- registered experiments
@dataclass(frozen=True)
class Experiment:
    name: str
    family: str                      # feature_groups | improvement | entity_holdout
    description: str
    columns: str = "full"            # a key of column_sets()
    params: dict = field(default_factory=dict)    # LightGBM overrides of lgbm.BASE_PARAMS
    train: dict = field(default_factory=dict)     # lgbm.train arguments (num_boost_round, early_stopping)
    holdout: str | None = None       # "test_entities": training rows of proxy entities active in the test month removed
    kind: str = "lightgbm"           # lightgbm | logistic_regression | hybrid
    components: tuple = ()           # hybrid: (model for entities seen in training, model for every other row)
    extra: tuple = ()                # point-in-time feature sets added to the columns: label_history_30d, entity_aggregates


EXPERIMENTS: dict[str, Experiment] = {e.name: e for e in [
    # 4.2 feature groups (full = the baseline itself, evaluated from its saved predictions)
    Experiment("transaction_only", "feature_groups", "transaction-table inputs only", "transaction_only"),
    Experiment("transaction_identity", "feature_groups", "transaction + identity inputs", "transaction_identity"),
    Experiment("transaction_entity", "feature_groups", "transaction + proxy-entity inputs", "transaction_entity"),
    Experiment("transaction_missingness", "feature_groups", "transaction + missingness inputs", "transaction_missingness"),
    Experiment("full_without_identity", "feature_groups", "every input that never reads the identity table (P1 variant)",
               "full_without_identity"),
    Experiment("full_without_entity", "feature_groups", "every input except the proxy-entity history", "full_without_entity"),
    # 4.4 model improvements (one change each; chosen on validation only)
    Experiment("class_weighted", "improvement", "positive class weighted by the training negative/positive ratio",
               params={"scale_pos_weight": "train_ratio"}),
    Experiment("regularized", "improvement", "fewer leaves, larger leaves, stronger L2, fewer features per tree",
               params={"num_leaves": 63, "min_data_in_leaf": 400, "lambda_l2": 10.0, "feature_fraction": 0.4}),
    Experiment("negative_downsampling", "improvement", "each tree sees 30% of legitimate and all fraud rows",
               params={"pos_bagging_fraction": 1.0, "neg_bagging_fraction": 0.3}),
    Experiment("regularized_without_entity", "improvement", "regularized settings, no proxy-entity history",
               "full_without_entity", params={"num_leaves": 63, "min_data_in_leaf": 400, "lambda_l2": 10.0, "feature_fraction": 0.4}),
    # 4.5 entity-aware protocol: every test-month entity is unseen in training
    Experiment("holdout_full", "entity_holdout", "full inputs; training rows of entities active in the test month removed",
               holdout="test_entities"),
    Experiment("holdout_without_entity", "entity_holdout", "no proxy-entity history; same entity holdout",
               "full_without_entity", holdout="test_entities"),
    # 4.4 hybrid scoring: route by what the training window knew about the entity (point-in-time)
    Experiment("hybrid_entity_routing", "improvement",
               "baseline for entities seen in training; the model without proxy-entity history for every other row; "
               "each calibrated (isotonic) on its own validation rows", kind="hybrid",
               components=(BASELINE, "full_without_entity")),
    # 4.4 new point-in-time features (computed from EARLIER transactions only; see extra_features)
    Experiment("label_history_30d", "improvement",
               "baseline inputs + the entity's confirmed-fraud history, using only labels at least 30 days old",
               extra=("label_history_30d",)),
    Experiment("label_history_60d", "improvement",
               "as label_history_30d with a 60-day label delay: test-month rows then see training-window labels only",
               extra=("label_history_60d",)),
    Experiment("entity_aggregates", "improvement",
               "baseline inputs + causal entity and card aggregates (amount spread, repeats, counter moves, card sharing)",
               extra=("entity_aggregates",)),
    Experiment("label_history_30d_aggregates", "improvement", "baseline inputs + both new feature sets",
               extra=("label_history_30d", "entity_aggregates")),
    # reproducibility of the logistic-regression baseline (Phase A finding)
    Experiment("lr_tight_tolerance", "baseline_check", "the delivered logistic regression with lbfgs tol=1e-6 (was 1e-4)",
               kind="logistic_regression", params={"tol": 1e-6, "max_iter": 5000}),
]}


# --------------------------------------------------------------------------- new point-in-time features
LABEL_DELAY_DAYS = 30


def _sorted_blocks(codes: np.ndarray, t: np.ndarray):
    n = len(codes)
    order = np.lexsort((np.arange(n), t, codes))                       # group, time, file order (as entity_features)
    c, ts = codes[order], t[order]
    pos = np.arange(n)
    start = np.r_[True, c[1:] != c[:-1]] if n else np.zeros(0, bool)
    gstart = np.maximum.accumulate(np.where(start, pos, 0)) if n else pos
    return order, c, ts, pos, gstart


def label_history(table: pd.DataFrame, delay_days: int = LABEL_DELAY_DAYS) -> pd.DataFrame:
    """The proxy entity's confirmed-fraud history, using only labels at least ``delay_days`` old.

    For a transaction at time t, only earlier transactions of the same proxy entity at time <= t - delay
    count: their labels would have arrived by t (chargebacks take weeks). A row never uses its own label,
    and with a 30-day delay no transaction of a 30-day month uses a label from that month. Rows without an
    entity key get NaN."""
    from finguard.features.proxy_entity import build_proxy_entity
    key = build_proxy_entity(table)
    codes = pd.factorize(key, use_na_sentinel=True)[0].astype("int64")
    t = table[config.TIME].to_numpy(dtype="float64")
    y = table[config.TARGET].to_numpy(dtype="float64")
    order, c, ts, pos, gstart = _sorted_blocks(codes, t)
    ys = y[order]
    composite = c.astype("float64") * 1e9 + ts
    upper = np.searchsorted(composite, composite - delay_days * config.SECONDS_PER_DAY, side="right")
    upper = np.maximum(upper, gstart)                                    # rows of the same entity with time <= t - delay
    known = (upper - gstart).astype("float64")
    cumf = np.r_[0.0, np.cumsum(ys)]
    fraud = cumf[upper] - cumf[gstart]
    last = np.maximum.accumulate(np.where(ys == 1, pos, -1))
    lf = np.where(upper > gstart, last[np.maximum(upper - 1, 0)], -1)
    lf = np.where(lf >= gstart, lf, -1)
    days_since = np.where(lf >= 0, (ts - ts[np.maximum(lf, 0)]) / config.SECONDS_PER_DAY, np.nan)
    cols = {"lab_known_txn": known, "lab_known_fraud": fraud,
            "lab_fraud_share": np.where(known > 0, fraud / np.maximum(known, 1), np.nan), "lab_days_since_fraud": days_since}
    out = np.empty((len(t), len(cols)), dtype="float32")
    for j, v in enumerate(cols.values()):
        v = v.astype("float64").copy()
        v[c < 0] = np.nan
        out[order, j] = v
    return pd.DataFrame(out, columns=list(cols), index=table.index)


def entity_aggregates(table: pd.DataFrame) -> pd.DataFrame:
    """Causal aggregates over EARLIER transactions (no label): per proxy entity, the spread of past amounts,
    a z-score of this amount, exact repeats of this amount, distinct products so far, and how the C1, C13 and
    C14 counters moved since the entity's previous transaction; per card1, earlier transactions overall and in
    24 h, and how many proxy entities have used the card so far."""
    from finguard.features.proxy_entity import build_proxy_entity
    key = build_proxy_entity(table)
    n = len(table)
    t = table[config.TIME].to_numpy(dtype="float64")
    codes = pd.factorize(key, use_na_sentinel=True)[0].astype("int64")
    order, c, ts, pos, gstart = _sorted_blocks(codes, t)
    s = table.iloc[order].reset_index(drop=True)
    g = pd.Series(c)
    prev = (pos - gstart).astype("float64")
    amt = s["TransactionAmt"].to_numpy(dtype="float64")
    cs = pd.Series(amt).groupby(c, sort=False).cumsum().to_numpy() - amt
    cs2 = pd.Series(amt ** 2).groupby(c, sort=False).cumsum().to_numpy() - amt ** 2
    mean = np.where(prev > 0, cs / np.maximum(prev, 1), np.nan)
    var = np.where(prev > 1, cs2 / np.maximum(prev, 1) - mean ** 2, np.nan)
    std = np.sqrt(np.clip(var, 0, None))
    z = np.where(std > 0, (amt - mean) / np.where(std > 0, std, 1), np.nan)
    same = pd.DataFrame({"c": c, "a": amt}).groupby(["c", "a"], sort=False).cumcount().to_numpy().astype("float64")
    pc = s["ProductCD"].astype("object").fillna("<na>").to_numpy()
    first_pc = ~pd.DataFrame({"c": c, "p": pc}).duplicated(["c", "p"]).to_numpy()
    cpc = np.cumsum(first_pc)
    n_pc = (cpc - cpc[gstart] + first_pc[gstart]).astype("float64")
    cols = {"agg_amt_std_prev": std, "agg_amt_z": z, "agg_same_amt_prev": same, "agg_n_products": n_pc}
    for col in ("C1", "C13", "C14"):
        v = s[col].to_numpy(dtype="float64")
        pv = np.r_[np.nan, v[:-1]]
        pv[pos == gstart] = np.nan
        cols[f"agg_d{col}"] = v - pv
    ent = np.empty((n, len(cols)), dtype="float64")
    for j, v in enumerate(cols.values()):
        v = np.asarray(v, dtype="float64").copy()
        v[c < 0] = np.nan
        ent[order, j] = v
    # card1 level (no entity key needed; rows without card1 get NaN)
    card = table["card1"].to_numpy(dtype="float64")
    ccodes = np.where(np.isnan(card), -1, pd.factorize(card)[0]).astype("int64")
    o2, c2, t2, p2, g2 = _sorted_blocks(ccodes, t)
    cprev = (p2 - g2).astype("float64")
    comp = c2.astype("float64") * 1e9 + t2
    c24 = (p2 - np.maximum(np.searchsorted(comp, comp - 86_400, side="left"), g2)).astype("float64")
    ek = key.astype("object").to_numpy()[o2]
    firstk = ~pd.DataFrame({"c": c2, "k": ek}).duplicated(["c", "k"]).to_numpy() & pd.notna(ek)
    ck = np.cumsum(firstk)
    n_ent = (ck - ck[g2] + firstk[g2]).astype("float64")
    card_cols = {"card1_prev_txn": cprev, "card1_txn_24h": c24, "card1_n_entities": n_ent}
    cardv = np.empty((n, len(card_cols)), dtype="float64")
    for j, v in enumerate(card_cols.values()):
        v = v.copy()
        v[c2 < 0] = np.nan
        cardv[o2, j] = v
    return pd.DataFrame(np.hstack([ent, cardv]).astype("float32"), columns=list(cols) + list(card_cols), index=table.index)


EXTRA = {"label_history_30d": label_history, "entity_aggregates": entity_aggregates,
         "label_history_60d": lambda table: label_history(table, delay_days=60)}


def with_extra(fs, names: tuple[str, ...]):
    """A copy of the feature set with the extra point-in-time columns appended (same row order)."""
    from types import SimpleNamespace
    from finguard.data.ingest import load_table
    table = load_table("train")
    if not np.array_equal(table[config.KEY].to_numpy(), fs.transaction_id):
        raise AssertionError("interim table and feature cache are not in the same row order")
    frames = [EXTRA[n](table) for n in names]
    extra = pd.concat(frames, axis=1)
    X = np.hstack([np.asarray(fs.X), extra.to_numpy(dtype="float32")])
    return SimpleNamespace(**{k: getattr(fs, k) for k in ("categorical", "y", "day", "transaction_id", "entity", "scheme", "builder")},
                           X=X, columns=list(fs.columns) + list(extra.columns), masks=fs.masks,
                           cols=lambda names_, _c=list(fs.columns) + list(extra.columns): [_c.index(x) for x in names_]), list(extra.columns)


# --------------------------------------------------------------------------- runs
def _runs_csv() -> Path:
    return REPORT_DIR / "runs.csv"


def _append_run(row: dict) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    f = _runs_csv()
    new = not f.exists()
    with open(f, "a", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def _holdout_mask(fs, kind: str | None) -> np.ndarray | None:
    if kind is None:
        return None
    if kind != "test_entities":
        raise ValueError(f"unknown holdout {kind}")
    m = fs.masks
    ent = np.asarray(fs.entity, dtype=object)
    test_ents = {e for e in ent[m["test"]] if e is not None}
    keep = np.array([e is None or e not in test_ents for e in ent])
    return m["train"] & keep


def _resolve_params(exp: Experiment, fs, train_mask: np.ndarray) -> dict:
    p = dict(exp.params)
    if p.get("scale_pos_weight") == "train_ratio":
        y = fs.y[train_mask]
        p["scale_pos_weight"] = float((y == 0).sum() / max((y == 1).sum(), 1))
    return p


def _start(exp: Experiment, extra: dict) -> tuple[str, Path, dict]:
    run_id = FP.new_run_id(exp.name)
    d = EXP_DIR / run_id
    d.mkdir(parents=True, exist_ok=False)
    cfg = {"run_id": run_id, "experiment": asdict(exp), "status": "running", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "split_days": config.SPLIT_DAYS, "seed": config.RANDOM_SEED, **extra,
           "code": FP.code_closure(["finguard.experiments"]), "environment": FP.environment()}
    (d / "config.json").write_text(json.dumps(cfg, indent=1, default=str), encoding="utf-8")
    return run_id, d, cfg


def _finish(exp: Experiment, run_id: str, d: Path, cfg: dict, info: dict, files: tuple[str, ...]) -> str:
    (d / "info.json").write_text(json.dumps(info, indent=1, default=float), encoding="utf-8")
    cfg |= {"status": "finished", "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
            "outputs": {f: FP.sha256(d / f) for f in files + ("info.json",)}}
    (d / "config.json").write_text(json.dumps(cfg, indent=1, default=str), encoding="utf-8")
    _append_run({"run_id": run_id, "experiment": exp.name, "family": exp.family, "created": cfg["created"],
                 "n_features": info.get("n_features"), "best_iteration": info.get("best_iteration"),
                 "valid_pr_auc": round(info["valid"]["pr_auc"], 6), "test_pr_auc": round(info["test"]["pr_auc"], 6),
                 "config_sha256": FP.digest({k: cfg.get(k) for k in ("experiment", "params_override", "train", "base_params")})})
    P2.log(f"{run_id}: valid PR-AUC {info['valid']['pr_auc']:.4f}")
    return run_id


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype="float64"), 1e-15, 1 - 1e-15)
    return np.log(p / (1 - p))


def run_hybrid(exp: Experiment) -> str:
    """Route each row by the entity status known at prediction time; no training, validation-only calibration.

    Rows whose proxy entity was seen in the training window (with or without a fraud label) take the first
    component's probability; every other row (never seen in training, no entity key) the second one's.
    Each component gets an isotonic calibrator fitted on its own validation rows, so both probabilities are
    on the scale of observed fraud rates. Ties inside an isotonic plateau are broken by the component's raw
    score ((1 - 1e-6) p + 1e-6 sigmoid(raw / 10), strictly increasing), so the ranking inside each route is kept."""
    ctx = context()
    comp = [predictions(c)[0] for c in exp.components]
    srcs = [predictions(c)[1] for c in exp.components]
    run_id, d, cfg = _start(exp, {"components": dict(zip(exp.components, srcs)),
                                  "route": "seen in training (with or without a fraud label) -> first component"})
    known = {part: np.isin(ctx[part]["entity_status"], [E.STATUS_KNOWN, E.STATUS_KNOWN_FRAUD]) for part in ("valid", "test")}
    out = {"valid_idx": ctx["valid"]["rows"], "test_idx": ctx["test"]["rows"]}
    for part in ("valid", "test"):
        out[f"{part}_raw"] = np.zeros(len(ctx[part]["rows"]))
    for i, p in enumerate(comp):
        sel_v = known["valid"] if i == 0 else ~known["valid"]
        iso = calibration.fit_isotonic(p["valid_raw"][sel_v], ctx["valid"]["y"][sel_v])        # validation labels only
        for part in ("valid", "test"):
            sel = known[part] if i == 0 else ~known[part]
            raw = p[f"{part}_raw"][sel]
            # convex blend: strictly increasing in the raw score, stays inside (0, 1), moves p by at most 1e-6
            out[f"{part}_raw"][sel] = _logit((1 - 1e-6) * iso.predict(raw) + 1e-6 * bundle.sigmoid(raw / 10))
    np.savez_compressed(d / "preds.npz", **out)
    info = {"run_id": run_id, "rows_routed_to_first": {k: int(v.sum()) for k, v in known.items()},
            "valid": M.ranking(ctx["valid"]["y"], out["valid_raw"], KS), "test": M.ranking(ctx["test"]["y"], out["test_raw"], KS)}
    return _finish(exp, run_id, d, cfg, info, ("preds.npz",))


def run_logistic(exp: Experiment, codes: str = "numeric") -> str:
    """The delivered logistic regression (same preprocessing, same C grid, chosen on validation PR-AUC)
    with the solver settings in ``exp.params``."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from finguard.models import linear
    fs = dataset.load("main", "numeric")
    m = fs.masks
    cols = fs.builder.columns_
    run_id, d, cfg = _start(exp, {"codes_as": "numeric", "solver": dict(exp.params), "Cs": [0.001, 0.003, 0.01, 0.03, 0.1, 1.0]})
    tr = pd.DataFrame(np.asarray(fs.X[m["train"]]), columns=cols)
    va = pd.DataFrame(np.asarray(fs.X[m["valid"]]), columns=cols)
    prep = linear.LinearPreprocessor(fs.builder).fit(tr)
    Xtr, Xva = prep.transform(tr), prep.transform(va)
    del tr
    grid, best = {}, None
    for C in cfg["Cs"]:
        clf = LogisticRegression(C=C, max_iter=exp.params.get("max_iter", 1000), tol=exp.params.get("tol", 1e-4)).fit(Xtr, fs.y[m["train"]])
        ap = float(average_precision_score(fs.y[m["valid"]], clf.decision_function(Xva)))
        grid[str(C)] = {"valid_pr_auc": ap, "iterations": int(np.max(clf.n_iter_))}
        P2.log(f"{run_id}: C={C} valid PR-AUC {ap:.6f} ({grid[str(C)]['iterations']} iterations)")
        if best is None or ap > grid[str(best[0])]["valid_pr_auc"]:
            best = (C, clf)
    te = pd.DataFrame(np.asarray(fs.X[m["test"]]), columns=cols)
    preds = {"valid_idx": np.flatnonzero(m["valid"]), "valid_raw": best[1].decision_function(Xva),
             "test_idx": np.flatnonzero(m["test"]), "test_raw": best[1].decision_function(prep.transform(te))}
    np.savez_compressed(d / "preds.npz", **preds)
    info = {"run_id": run_id, "C": best[0], "grid": grid, "n_features": len(prep.feature_names_),
            "valid": M.ranking(fs.y[m["valid"]], preds["valid_raw"], KS), "test": M.ranking(fs.y[m["test"]], preds["test_raw"], KS)}
    return _finish(exp, run_id, d, cfg, info, ("preds.npz",))


def run(name: str, codes: str = "numeric") -> str:
    """Run one registered experiment; returns its run ID. Never touches artifacts/phase2."""
    exp = EXPERIMENTS[name]
    if exp.kind == "hybrid":
        return run_hybrid(exp)
    if exp.kind == "logistic_regression":
        return run_logistic(exp, codes)
    fs = dataset.load("main", codes)
    cols = column_sets(fs.builder)[exp.columns]
    if exp.extra:
        fs, added = with_extra(fs, exp.extra)
        cols = cols + added
    tmask = _holdout_mask(fs, exp.holdout)
    train_rows = fs.masks["train"] if tmask is None else tmask
    params = _resolve_params(exp, fs, train_rows)
    run_id = FP.new_run_id(name)
    d = EXP_DIR / run_id
    d.mkdir(parents=True, exist_ok=False)
    cfg = {"run_id": run_id, "experiment": asdict(exp), "status": "running", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "codes_as": codes, "split_days": config.SPLIT_DAYS, "seed": config.RANDOM_SEED,
           "base_params": lgbm.BASE_PARAMS, "params_override": params, "train": P2._train_config(dict(exp.train, columns=cols)),
           "n_features": len(cols), "train_rows": int(train_rows.sum()), "train_frauds": int(fs.y[train_rows].sum()),
           "code": FP.code_closure(["finguard.experiments", "finguard.models.lgbm"]), "environment": FP.environment(),
           "upstream": FP.upstream_hashes([dataset.cache_dir("main", codes)])}
    (d / "config.json").write_text(json.dumps(cfg, indent=1, default=str), encoding="utf-8")
    (d / "columns.json").write_text(json.dumps({"columns": cols}), encoding="utf-8")
    P2.log(f"{run_id}: {exp.description} ({len(cols)} inputs, {int(train_rows.sum()):,} training rows)")
    model = lgbm.train(fs, columns=cols, params=params, train_mask=tmask, log_every=0, **exp.train)
    preds = P2._score_split(model, fs)
    model.booster.save_model(str(d / "model.txt"), num_iteration=model.best_iteration)
    np.savez_compressed(d / "preds.npz", **preds)
    va, te = fs.masks["valid"], fs.masks["test"]
    info = {"run_id": run_id, "best_iteration": model.best_iteration, "seconds": model.seconds, "n_features": len(cols),
            "valid": M.ranking(fs.y[va], preds["valid_raw"], KS), "test": M.ranking(fs.y[te], preds["test_raw"], KS)}
    (d / "info.json").write_text(json.dumps(info, indent=1, default=float), encoding="utf-8")
    cfg |= {"status": "finished", "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "outputs": {
        f: FP.sha256(d / f) for f in ("model.txt", "preds.npz", "info.json", "columns.json")}}
    (d / "config.json").write_text(json.dumps(cfg, indent=1, default=str), encoding="utf-8")
    _append_run({"run_id": run_id, "experiment": name, "family": exp.family, "created": cfg["created"],
                 "n_features": len(cols), "best_iteration": model.best_iteration,
                 "valid_pr_auc": round(info["valid"]["pr_auc"], 6), "test_pr_auc": round(info["test"]["pr_auc"], 6),
                 "config_sha256": FP.digest({k: cfg[k] for k in ("experiment", "params_override", "train", "base_params")})})
    P2.log(f"{run_id}: best_iter={model.best_iteration} valid PR-AUC {info['valid']['pr_auc']:.4f} ({model.seconds:.0f}s)")
    return run_id


def latest_run(name: str) -> Path | None:
    """The newest finished run of an experiment (run IDs sort by time)."""
    if not EXP_DIR.is_dir():
        return None
    runs = [d for d in EXP_DIR.glob(f"{name}-*") if (d / "config.json").exists()]
    for d in sorted(runs, key=lambda d: (d / "config.json").stat().st_mtime_ns, reverse=True):   # the last one finished
        try:
            if json.loads((d / "config.json").read_text(encoding="utf-8")).get("status") == "finished":
                return d
        except (OSError, json.JSONDecodeError):
            continue
    return None


def predictions(name: str) -> tuple[dict[str, np.ndarray], str]:
    """Saved predictions of an experiment (its latest run) or of the baseline."""
    if name == BASELINE:
        return P2.load_preds(f"lgbm_{P2.selected_codes()}"), f"artifacts/phase2/lgbm_{P2.selected_codes()}"
    d = latest_run(name)
    if d is None:
        raise FileNotFoundError(f"no finished run of {name}: python -m finguard.experiments run {name}")
    with np.load(d / "preds.npz") as z:
        return {k: z[k] for k in z.files}, d.name


# --------------------------------------------------------------------------- evaluation context
STATUS_VALID_SEEN = "never in training, seen in the validation month"
STATUS_TEST_EARLIER = "never in training, earlier test-month transactions only"
ENTITY_GROUPS = (E.STATUS_NEVER_FIRST, STATUS_VALID_SEEN, STATUS_TEST_EARLIER, E.STATUS_KNOWN, E.STATUS_KNOWN_FRAUD, E.STATUS_NO_KEY)


def context(codes: str = "numeric") -> dict:
    """Row groups of the validation and test months, all known at prediction time (no label of the
    evaluated month is read): identity presence, entity status, new card+address pair, new device for
    the entity, week."""
    from finguard.data.ingest import load_table
    from finguard.features.novelty import novelty_flags
    fs = dataset.load("main", codes)
    m = fs.masks
    df = load_table("train")
    if not np.array_equal(df[config.KEY].to_numpy(), fs.transaction_id):
        raise AssertionError("interim table and feature cache are not in the same row order")
    has_id = np.asarray(fs.X[:, fs.columns.index("has_identity")]) == 1
    ent = np.asarray(fs.entity, dtype=object)
    day = np.asarray(fs.day)
    tr = m["train"]
    card_addr = (df["card1"].astype("string") + "|" + df["addr1"].astype("string")).to_numpy(dtype=object)
    seen_pairs = {p for p in card_addr[tr] if isinstance(p, str)}
    flags = novelty_flags(df)
    out = {"fs": fs, "df_rows": len(df)}
    for part in ("valid", "test"):
        rows = np.flatnonzero(m[part])
        st = E.entity_status(fs.entity, fs.day, fs.y, rows, transaction_id=fs.transaction_id)
        if part == "test":
            vmonth = {e for e in ent[m["valid"]] if e is not None}
            hist = st == E.STATUS_NEVER_HISTORY
            in_v = np.array([e in vmonth for e in ent[rows]])
            st = st.copy()
            st[hist & in_v] = STATUS_VALID_SEEN
            st[hist & ~in_v] = STATUS_TEST_EARLIER
        pair = card_addr[rows]
        out[part] = {
            "rows": rows, "y": fs.y[rows].astype(int), "entity": ent[rows],
            "identity": np.where(has_id[rows], E.IDENTITY_LABELS[0], E.IDENTITY_LABELS[1]),
            "entity_status": st,
            "card_address": np.where([not isinstance(p, str) for p in pair], "card1 or addr1 missing",
                                     np.where([p in seen_pairs for p in pair], "card1+addr1 seen in training",
                                              "card1+addr1 new since training")),
            "device_novelty": np.where(np.isnan(flags["flag_new_device"].to_numpy()[rows]), "no entity key",
                                       np.where(flags["flag_new_device"].to_numpy()[rows] == 1, "new device brand for the entity",
                                                "no new device brand")),
            "week": np.array([f"days {d0}-{min(d0 + 6, config.SPLIT_DAYS[part][1])}" for d0 in
                              (config.SPLIT_DAYS[part][0] + 7 * ((day[rows] - config.SPLIT_DAYS[part][0]) // 7))], dtype=object),
        }
    return out


def _orders(v: np.ndarray) -> list[str]:
    return list(pd.unique(v))


# --------------------------------------------------------------------------- evaluation
def evaluate(name: str, ctx: dict, base: dict | None = None, B_: int = B) -> dict:
    """Full metric set of one experiment on both months, plus the paired difference with the baseline
    on the test month (same entity blocks for both models). Calibration: isotonic on validation."""
    p, source = predictions(name)
    out = {"experiment": name, "source": source}
    v, t = ctx["valid"], ctx["test"]
    if not (np.array_equal(p["valid_idx"], v["rows"]) and np.array_equal(p["test_idx"], t["rows"])):
        raise AssertionError(f"{name}: predictions do not line up with the validation and test months")
    iso = calibration.fit_isotonic(p["valid_raw"], v["y"])
    for part, raw, g in (("valid", p["valid_raw"], v), ("test", p["test_raw"], t)):
        r = M.ranking(g["y"], raw, KS)
        pc = iso.predict(raw)
        r |= {"brier_uncalibrated": float(np.mean((bundle.sigmoid(raw) - g["y"]) ** 2)),
              "brier_calibrated": float(np.mean((pc - g["y"]) ** 2)), "ece_calibrated": M.ece(g["y"], pc, bundle.ECE_BINS)}
        never = ~np.isin(g["entity_status"], [E.STATUS_KNOWN, E.STATUS_KNOWN_FRAUD, E.STATUS_NO_KEY])
        r["pr_auc_never_seen_in_training"] = M.ranking(g["y"][never], raw[never])["pr_auc"] if g["y"][never].any() else float("nan")
        r["rows_never_seen_in_training"] = int(never.sum())
        if part == "test":
            lo, hi = M.bootstrap(g["y"], raw, B=B_, groups=g["entity"])["pr_auc"]
            r |= {"pr_auc_lo": lo, "pr_auc_hi": hi}
            r["calibration_note"] = "isotonic fitted on the validation month; test = evaluation only"
        else:
            r["calibration_note"] = "isotonic fitted here: calibrated Brier and ECE are in-sample"
        out[part] = r
        groups = {}
        for key in ("identity", "entity_status", "card_address", "device_novelty", "week"):
            order = list(ENTITY_GROUPS) if key == "entity_status" and part == "test" else _orders(g[key])
            tab = E.group_table(g["y"], raw, g[key], order=order, entity=g["entity"] if part == "test" else None,
                                B=B_ if part == "test" and key in ("identity", "entity_status") else 0)
            groups[key] = tab.to_dict("records")
        out[f"{part}_groups"] = groups
    if base is not None and name != BASELINE:
        diffs = {}
        for label, mask in [("all test rows", np.ones(len(t["y"]), bool))] + [
                (s, t["entity_status"] == s) for s in ENTITY_GROUPS] + [(s, t["identity"] == s) for s in E.IDENTITY_LABELS]:
            if mask.sum() == 0 or t["y"][mask].sum() == 0:
                continue
            d = E.paired_difference_blocks(t["y"][mask], p["test_raw"][mask], base["test_raw"][mask], groups=t["entity"][mask], B=B_)
            diffs[label] = {"difference": d["pr_auc"]["difference"], "lo": d["pr_auc"]["ci95"][0], "hi": d["pr_auc"]["ci95"][1],
                            "share_resamples_not_better": d["pr_auc"]["share_resamples_not_better"]}
        out["test_minus_baseline_pr_auc"] = diffs
        vd = M.ranking(v["y"], p["valid_raw"])["pr_auc"] - M.ranking(v["y"], base["valid_raw"])["pr_auc"]
        out["valid_minus_baseline_pr_auc"] = vd
    return out


def _flat(ev: dict, n_features: int | None) -> dict:
    t, v = ev["test"], ev["valid"]
    eg = {r["label"]: r for r in ev["test_groups"]["entity_status"]}
    ig = {r["label"]: r for r in ev["test_groups"]["identity"]}
    d = ev.get("test_minus_baseline_pr_auc", {}).get("all test rows", {})
    return {"experiment": ev["experiment"], "source": ev["source"], "n_features": n_features,
            "valid_pr_auc": v["pr_auc"], "valid_pr_auc_never_seen": v["pr_auc_never_seen_in_training"],
            "test_pr_auc": t["pr_auc"], "test_pr_auc_never_seen": t["pr_auc_never_seen_in_training"], "test_pr_auc_lo": t["pr_auc_lo"], "test_pr_auc_hi": t["pr_auc_hi"],
            "test_roc_auc": t["roc_auc"], "test_brier_uncalibrated": t["brier_uncalibrated"], "test_brier_calibrated": t["brier_calibrated"],
            "test_ece_calibrated": t["ece_calibrated"], "test_precision@1%": t["precision@1%"], "test_recall@1%": t["recall@1%"],
            "test_recall@5%": t["recall@5%"], "test_recall@10%": t["recall@10%"],
            "test_pr_auc_with_identity": ig[E.IDENTITY_LABELS[0]]["pr_auc"], "test_pr_auc_without_identity": ig[E.IDENTITY_LABELS[1]]["pr_auc"],
            **{f"test_pr_auc[{k}]": eg[k]["pr_auc"] for k in ENTITY_GROUPS},
            "test_diff_vs_baseline": d.get("difference"), "test_diff_lo": d.get("lo"), "test_diff_hi": d.get("hi"),
            "valid_diff_vs_baseline": ev.get("valid_minus_baseline_pr_auc")}


def evaluate_family(family: str, ctx: dict | None = None) -> pd.DataFrame:
    """Evaluate the baseline and every finished experiment of a family; write per-run evaluation.json
    and reports/experiments/<family>.{csv,json} (a view of the runs it names)."""
    ctx = context() if ctx is None else ctx
    base, _ = predictions(BASELINE)
    names = [BASELINE] + [e.name for e in EXPERIMENTS.values() if e.family == family]
    rows, full = [], {}
    for n in names:
        d = None if n == BASELINE else latest_run(n)
        if n != BASELINE and d is None:
            P2.log(f"{n}: no finished run; skipped")
            continue
        ev = evaluate(n, ctx, base)
        cols_file = d / "columns.json" if d is not None else P2.ART / f"lgbm_{P2.selected_codes()}" / "columns.json"
        nf = (len(json.loads(cols_file.read_text(encoding="utf-8"))["columns"]) if cols_file.exists()
              else json.loads((d / "info.json").read_text(encoding="utf-8")).get("n_features"))
        if d is not None:
            (d / "evaluation.json").write_text(json.dumps(ev, indent=1, default=float), encoding="utf-8")
        full[n] = ev
        rows.append(_flat(ev, nf))
        P2.log(f"{n}: test PR-AUC {ev['test']['pr_auc']:.4f}")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(rows)
    t.to_csv(REPORT_DIR / f"{family}.csv", index=False)
    (REPORT_DIR / f"{family}.json").write_text(json.dumps({"family": family, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                         "evaluations": full}, indent=1, default=float), encoding="utf-8")
    return t


# --------------------------------------------------------------------------- model selection (4.6)
RULE = {"min_valid_gain": 0.005, "max_valid_never_seen_loss": 0.005}
RULE_TEXT = ("A candidate replaces the baseline only if, on the VALIDATION month, its PR-AUC is at least 0.005 higher "
             "AND its PR-AUC on rows whose entity was never seen in training is at most 0.005 lower. The test month is "
             "reported for every candidate and never used to choose. Ties go to the simpler, already-deployed baseline.")


def _latency_ms_per_10k(name: str, ctx: dict) -> float | None:
    """Median wall time of three LightGBM predictions on the first 10,000 test rows (raw score)."""
    import lightgbm as lgb
    exp = EXPERIMENTS.get(name)
    if name == BASELINE:
        model, cols = P2.ART / f"lgbm_{P2.selected_codes()}" / "model.txt", None
    elif exp is not None and exp.kind == "lightgbm" and latest_run(name) is not None:
        model, cols = latest_run(name) / "model.txt", None
    elif exp is not None and exp.kind == "hybrid":
        parts = [_latency_ms_per_10k(c, ctx) for c in exp.components]
        return None if None in parts else float(sum(parts))
    else:
        return None
    b = lgb.Booster(model_file=str(model))
    fs = ctx["fs"]
    rows = ctx["test"]["rows"][:10_000]
    if exp is not None and exp.extra:                    # model prediction only; extra columns built for these rows
        cache = ctx.setdefault("_extra", {})
        for n in exp.extra:
            if n not in cache:
                from finguard.data.ingest import load_table
                if "_table" not in ctx:
                    ctx["_table"] = load_table("train")
                cache[n] = EXTRA[n](ctx["_table"]).iloc[rows]
        extra = pd.concat([cache[n] for n in exp.extra], axis=1)
        frame = pd.DataFrame(np.asarray(fs.X[rows]), columns=fs.columns)
        frame = pd.concat([frame.reset_index(drop=True), extra.reset_index(drop=True)], axis=1)
        X = frame[b.feature_name()].to_numpy(dtype="float32")
    else:
        X = np.asarray(fs.X[rows][:, fs.cols(b.feature_name())])
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        b.predict(X, raw_score=True)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def selection(families: tuple[str, ...] = ("feature_groups", "improvement"), ctx: dict | None = None) -> dict:
    """Multi-criteria table of the candidates and the decision under RULE (validation only)."""
    ctx = context() if ctx is None else ctx
    rows = []
    for fam in families:
        f = REPORT_DIR / f"{fam}.csv"
        if f.exists():
            rows.append(pd.read_csv(f).assign(family=fam))
    if not rows:
        raise FileNotFoundError("no evaluated family: python -m finguard.experiments evaluate feature_groups")
    t = pd.concat(rows).drop_duplicates("experiment").reset_index(drop=True)
    base = t.loc[t["experiment"] == BASELINE].iloc[0]
    t["valid_gain"] = t["valid_pr_auc"] - base["valid_pr_auc"]
    t["valid_never_seen_change"] = t["valid_pr_auc_never_seen"] - base["valid_pr_auc_never_seen"]
    t["qualifies"] = (t["valid_gain"] >= RULE["min_valid_gain"]) & (t["valid_never_seen_change"] >= -RULE["max_valid_never_seen_loss"])
    t.loc[t["experiment"] == BASELINE, "qualifies"] = False
    t["latency_ms_per_10k_rows"] = [_latency_ms_per_10k(n, ctx) for n in t["experiment"]]
    ctx.pop("_table", None)
    ctx.pop("_extra", None)
    q = t[t["qualifies"]].sort_values("valid_pr_auc", ascending=False)
    winner = q.iloc[0]["experiment"] if len(q) else BASELINE
    keep = ["experiment", "family", "n_features", "valid_pr_auc", "valid_gain", "valid_pr_auc_never_seen", "valid_never_seen_change",
            "qualifies", "test_pr_auc", "test_pr_auc_lo", "test_pr_auc_hi", "test_diff_vs_baseline", "test_diff_lo", "test_diff_hi",
            "test_pr_auc_never_seen", "test_precision@1%", "test_recall@5%", "test_brier_calibrated", "test_ece_calibrated",
            "latency_ms_per_10k_rows"]
    out = t[keep].sort_values("valid_pr_auc", ascending=False)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(REPORT_DIR / "selection.csv", index=False)
    res = {"rule": RULE, "rule_text": RULE_TEXT, "decision": winner,
           "decision_text": (f"{winner} qualifies under the rule and has the highest validation PR-AUC" if winner != BASELINE
                             else "no candidate qualifies: the baseline lgbm_numeric-v1 stays champion"),
           "table": out.to_dict("records")}
    (REPORT_DIR / "selection.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("report")
    sub.add_parser("list")
    r = sub.add_parser("run")
    r.add_argument("name", choices=list(EXPERIMENTS))
    s = sub.add_parser("suite")
    s.add_argument("family", choices=sorted({e.family for e in EXPERIMENTS.values()}))
    s.add_argument("--rerun", action="store_true", help="train again even when a finished run exists (new run IDs)")
    ev = sub.add_parser("evaluate")
    ev.add_argument("family", choices=sorted({e.family for e in EXPERIMENTS.values()}))
    sub.add_parser("overlap")
    a = ap.parse_args()
    if a.cmd == "list":
        for e in EXPERIMENTS.values():
            d = latest_run(e.name)
            print(f"{e.family:15s} {e.name:28s} {e.description}{'  [run ' + d.name + ']' if d else ''}")
    elif a.cmd == "run":
        print(run(a.name))
    elif a.cmd == "suite":
        for e in EXPERIMENTS.values():
            if e.family == a.family and (a.rerun or latest_run(e.name) is None):
                run(e.name)
    elif a.cmd == "evaluate":
        print(evaluate_family(a.family).to_string(index=False))
    elif a.cmd == "report":
        r = selection()
        print(pd.DataFrame(r["table"]).to_string(index=False))
        print("\n" + r["rule_text"] + "\nDecision: " + r["decision_text"])
    elif a.cmd == "overlap":
        print(json.dumps(overlap_report(dataset.load("main", P2.selected_codes()).builder), indent=1))


if __name__ == "__main__":
    main()
