"""P1 evaluation stages on top of Phase 2: input groups, test metrics by identity presence and by
proxy-entity status, and the transaction-only variant.

    python -m finguard.phase2_eval --stage groups      # steps 7, 8, 10: saved predictions only, no training
    python -m finguard.phase2_eval --stage variants    # step 9: trains ONE new model, variant_transaction_only

Stages and outputs:
  groups     reports/tables/phase2_feature_groups.csv     every tree input, its group, whether it reads the identity table
             reports/tables/phase2_identity_groups.csv    test metrics with / without an identity record
             reports/tables/phase2_entity_groups_v2.csv   test metrics by proxy-entity status (five groups)
             reports/tables/phase2_groups_check.json      consistency checks (incl. notebook 08's four groups reproduced)
  variants   artifacts/phase2/variant_transaction_only/   same config and seed, trained on the inputs that never read
                                                          the identity table
             reports/tables/phase2_variants.{csv,json}    paired comparison with the selected model

This is a separate module on purpose. The recorded DVC stages features, lgbm, calibrate, gap and phase2_report
depend on finguard/phase2.py, finguard/features/ and finguard/evaluation/; changing any of those files would make
`dvc status` report the champion as changed and `dvc repro` retrain it. Nothing here changes them: they are only
imported. The selected model, its predictions and every existing table are only read. Test-month labels are used
for evaluation only; the entity status reads training-window labels only.
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from finguard import config
from finguard import fingerprint as FP
from finguard import phase2 as P2
from finguard import stage_outputs as SO
from finguard.evaluation import metrics as M
from finguard.evaluation.metrics import _weighted_topk, ranking
from finguard.features.build import ENTITY_FEATURES, FeatureBuilder

VARIANT = "variant_transaction_only"
IDENTITY_LABELS = ("with an identity record", "without an identity record")
log = P2.log


# --------------------------------------------------------------------------- step 7: input groups
FEATURE_GROUPS = ("transaction", "identity", "entity", "missingness")
IDENTITY_DERIVED = ("DeviceType", "browser_family", "os_family", "device_brand", "browser_major", "os_major",
                    "screen_w", "screen_h", "has_identity", "freq_device")
_IDENTITY_COLUMN = re.compile(r"id_\d\d")


def _identity_source(col: str) -> bool:
    """A raw column that comes from the identity table."""
    return bool(_IDENTITY_COLUMN.fullmatch(col)) or col in ("DeviceType", "DeviceInfo")


def feature_sources(builder: FeatureBuilder) -> pd.DataFrame:
    """Every tree input with its group and whether computing it reads the identity table.

    group        identity     identity-table columns (id_01..id_38, DeviceType) and inputs derived from
                              them (browser, OS, device brand, screen size, has_identity, freq_device)
                 entity       the proxy-entity history (ENTITY_FEATURES)
                 missingness  n_missing, missing_pattern and the NaN-block flags
                 transaction  everything else: transaction-table columns and inputs derived from them
    reads_identity  True for the identity group and for three kinds of input outside it:
                 entity_n_devices (counts DeviceInfo), n_missing and missing_pattern (count identity
                 NaNs too), and the block flags whose first column is an identity column.
    The inputs with reads_identity False are the transaction-only feature set.
    """
    rows = []
    for c in builder.tree_columns:
        if c in ENTITY_FEATURES:
            g, reads, src = "entity", c == "entity_n_devices", "DeviceInfo" if c == "entity_n_devices" else "transaction history"
        elif c in ("n_missing", "missing_pattern"):
            g, reads, src = "missingness", True, "all source columns"
        elif c.startswith("block_present_"):
            first = builder.blocks_[int(c.rsplit("_", 1)[1]) - 1][0]
            g, reads, src = "missingness", _identity_source(first), first
        elif _IDENTITY_COLUMN.fullmatch(c) or c in IDENTITY_DERIVED:
            g, reads, src = "identity", True, "identity table"
        else:
            g, reads, src = "transaction", False, "transaction table"
        rows.append({"column": c, "group": g, "reads_identity": bool(reads), "source": src})
    return pd.DataFrame(rows)


def transaction_only_columns(builder: FeatureBuilder) -> list[str]:
    """Tree inputs whose computation never reads the identity table."""
    m = feature_sources(builder)
    return m.loc[~m["reads_identity"], "column"].tolist()


# --------------------------------------------------------------------------- metrics on groups of test rows
def _group_ids(groups: np.ndarray) -> tuple[np.ndarray, int]:
    """Integer block id per row; a row without a group is its own block."""
    g = pd.Series(groups, dtype=object)
    key = g.where(g.notna(), pd.Series([f"__row{i}" for i in range(len(g))], dtype=object))
    gid = pd.factorize(key)[0]
    return gid, int(gid.max()) + 1 if len(gid) else 0


def paired_difference_blocks(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, groups: np.ndarray, B: int = 1000,
                             seed: int = 0, ks: tuple[float, ...] = M.KS) -> dict:
    """Metric(a) - metric(b) with whole groups (proxy entities) resampled, the same group weights for both
    models: estimate, 95% CI, share of resamples <= 0. Same output as metrics.paired_difference, plus
    "resampling": "entity blocks"; that function (row resampling) is unchanged."""
    y = np.asarray(y).astype(int)
    s_a, s_b = np.asarray(s_a, dtype="float64"), np.asarray(s_b, dtype="float64")
    names = ["pr_auc"] + [f"recall@{k:.0%}" for k in ks]
    oa, ob = np.argsort(-s_a, kind="stable"), np.argsort(-s_b, kind="stable")

    def metrics(w):
        return ([average_precision_score(y, s_a, sample_weight=w) - average_precision_score(y, s_b, sample_weight=w)]
                + [_weighted_topk(y[oa], w[oa], k)[1] - _weighted_topk(y[ob], w[ob], k)[1] for k in ks])

    point = metrics(np.ones(len(y)))
    gid, n_groups = _group_ids(groups)
    rs = np.random.RandomState(seed)
    diffs: dict[str, list[float]] = {n: [] for n in names}
    for _ in range(B):
        w = np.bincount(rs.randint(0, n_groups, n_groups), minlength=n_groups)[gid].astype("float64")
        if (w * y).sum() == 0:
            continue
        for n, v in zip(names, metrics(w)):
            diffs[n].append(v)
    return {n: {"difference": float(p), "ci95": (float(np.percentile(diffs[n], 2.5)), float(np.percentile(diffs[n], 97.5))),
                "share_resamples_not_better": float(np.mean(np.asarray(diffs[n]) <= 0)), "resampling": "entity blocks"}
            for n, p in zip(names, point)}


def group_table(y: np.ndarray, s: np.ndarray, labels: np.ndarray, order: list[str] | None = None,
                entity: np.ndarray | None = None, B: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Ranking metrics per group of rows, one row per label, in ``order``.

    The columns match ``reports/tables/phase2_entity_groups.csv`` (label, n, share_rows, frauds,
    share_frauds, prevalence, pr_auc, lo, hi, roc_auc, lift_pr_auc_over_random), plus top-k precision and
    recall and the kind of interval. With ``entity`` the PR-AUC interval is an entity-block bootstrap;
    with ``B=0`` no interval is computed. A group without both classes gets NaN metrics."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype="float64")
    labels = np.asarray(labels, dtype=object)
    order = list(order) if order is not None else list(pd.unique(labels))
    rows = []
    for g in order:
        m = labels == g
        n, f = int(m.sum()), int(y[m].sum())
        row = {"label": g, "n": n, "share_rows": n / len(y), "frauds": f,
               "share_frauds": f / max(int(y.sum()), 1), "prevalence": f / n if n else float("nan")}
        if n and 0 < f < n:
            r = ranking(y[m], s[m])
            lo, hi = (M.bootstrap(y[m], s[m], B=B, seed=seed, groups=None if entity is None else np.asarray(entity, dtype=object)[m])["pr_auc"]
                      if B else (float("nan"), float("nan")))
            row |= {"pr_auc": r["pr_auc"], "lo": lo, "hi": hi, "roc_auc": r["roc_auc"],
                    "lift_pr_auc_over_random": r["pr_auc"] / r["prevalence"]}
            row |= {k: v for k, v in r.items() if "@" in k}
        else:
            row |= {"pr_auc": float("nan"), "lo": float("nan"), "hi": float("nan"), "roc_auc": float("nan"),
                    "lift_pr_auc_over_random": float("nan")}
        row["interval"] = ("none" if not B else "entity-block bootstrap" if entity is not None else "row bootstrap") + (f", B={B}" if B else "")
        rows.append(row)
    return pd.DataFrame(rows)


STATUS_NEVER = "never seen in training"
STATUS_KNOWN = "seen in training, no fraud label"
STATUS_KNOWN_FRAUD = "seen in training, had a fraud label"
STATUS_NO_KEY = "no entity key (card1, addr1 or D1 missing)"
STATUS_NEVER_FIRST = "never seen in training, first transaction"
STATUS_NEVER_HISTORY = "never seen in training, earlier transactions"
ENTITY_STATUS = (STATUS_NEVER, STATUS_KNOWN, STATUS_KNOWN_FRAUD, STATUS_NO_KEY)              # notebook 08's four groups
ENTITY_STATUS_DETAIL = (STATUS_NEVER_FIRST, STATUS_NEVER_HISTORY, STATUS_KNOWN, STATUS_KNOWN_FRAUD, STATUS_NO_KEY)


def entity_status(entity: np.ndarray, day: np.ndarray, y: np.ndarray, rows: np.ndarray,
                  train_days: tuple[int, int] | None = None, transaction_id: np.ndarray | None = None) -> np.ndarray:
    """What the training window knew about the proxy entity of each row in ``rows`` (indices).

    Labels are read for the training window only (``train_days``, default the main scheme's).
    Without ``transaction_id`` the four groups of notebook 08 are returned. With it, "never seen in
    training" is split by whether the entity has an EARLIER transaction anywhere in the data (in the
    validation month, or earlier in the evaluated month): those rows have entity history the model
    could use, though no training label; the others are the entity's first transaction."""
    lo, hi = train_days or config.SPLIT_DAYS["train"]
    ent = np.asarray(entity, dtype=object)
    day = np.asarray(day)
    tr = (day >= lo) & (day <= hi)
    known = {e for e in ent[tr] if e is not None and e == e}
    known_fraud = {e for e, yy in zip(ent[tr], np.asarray(y)[tr]) if e is not None and e == e and yy == 1}
    rows = np.asarray(rows)
    er = ent[rows]
    out = np.array([STATUS_NO_KEY if (e is None or e != e) else STATUS_KNOWN_FRAUD if e in known_fraud
                    else STATUS_KNOWN if e in known else STATUS_NEVER for e in er], dtype=object)
    if transaction_id is not None:
        tid = pd.Series(np.asarray(transaction_id, dtype="int64"))
        first = tid.groupby(pd.Series(ent, dtype=object)).transform("min").to_numpy()   # NaN for rows without a key
        earlier = np.asarray(tid)[rows] > first[rows]
        never = out == STATUS_NEVER
        out[never & earlier] = STATUS_NEVER_HISTORY
        out[never & ~earlier] = STATUS_NEVER_FIRST
    return out


# --------------------------------------------------------------------------- stages
def _test_view(fs, name: str) -> dict:
    """Saved test-month predictions of ``name`` lined up with the feature set (nothing is fitted)."""
    p = P2.load_preds(name)
    te = np.flatnonzero(fs.masks["test"])
    if not np.array_equal(p["test_idx"], te):
        raise AssertionError(f"saved {name} predictions do not line up with the test month")
    has_id = np.asarray(fs.X[te, fs.columns.index("has_identity")]) == 1
    return {"idx": te, "raw": p["test_raw"], "y": fs.y[te].astype(int), "entity": fs.entity[te], "has_identity": has_id}


def groups_spec() -> FP.Stage:
    codes = P2.selected_codes()
    return FP.Stage("groups", config.TABLE_DIR, SO.GROUPS_OUTPUTS,
                    config={"model": f"lgbm_{codes}", "bootstrap": {"B": 1000, "seed": 0, "blocks": "proxy entity"},
                            "identity_labels": IDENTITY_LABELS, "entity_status": ENTITY_STATUS_DETAIL,
                            "train_days": config.SPLIT_DAYS["train"]},
                    upstream=[P2.ART / "selection.json", P2.ART / f"lgbm_{codes}" / "preds.npz", P2.dataset.cache_dir("main", codes),
                              config.TABLE_DIR / "phase2_entity_groups.csv"],
                    code=["finguard.phase2_eval"])


def variant_spec() -> FP.Stage:
    codes = P2.selected_codes()
    cols = transaction_only_columns(P2.dataset.load("main", codes).builder)
    return P2.fit_spec(VARIANT, "main", codes, True, columns=cols)


def comparison_spec() -> FP.Stage:
    codes = P2.selected_codes()
    return FP.Stage("variants_comparison", config.TABLE_DIR, SO.VARIANTS_OUTPUTS,
                    config={"selected": f"lgbm_{codes}", "variant": VARIANT, "bootstrap": {"B": 1000, "seed": 0, "blocks": "proxy entity"},
                            "subsets": ["all test rows", *IDENTITY_LABELS]},
                    upstream=[P2.ART / VARIANT / "preds.npz", P2.ART / VARIANT / "info.json", P2.ART / f"lgbm_{codes}" / "preds.npz",
                              P2.dataset.cache_dir("main", codes)],
                    code=["finguard.phase2_eval"])


def stage_groups(force: bool) -> None:
    """P1 steps 7, 8 and 10, from saved predictions only: the input groups, test metrics with and
    without an identity record, and by proxy-entity status (four groups as in notebook 08, then five).
    Writes new tables; phase2_entity_groups.csv is only read, to check that its four groups are reproduced."""
    T = config.TABLE_DIR
    spec = groups_spec()
    if P2._done(spec, force):
        log("groups: done already")
        return
    codes = P2.selected_codes()
    fs = P2.dataset.load("main", codes)
    v = _test_view(fs, f"lgbm_{codes}")
    checks = []

    def check(what: str, ok: bool, detail: str) -> None:
        checks.append({"check": what, "passed": bool(ok), "detail": detail})

    fmap = feature_sources(fs.builder)
    fmap.to_csv(T / "phase2_feature_groups.csv", index=False)
    counts = fmap["group"].value_counts().to_dict()
    check("every model input in exactly one group",
          len(fmap) == len(fs.builder.tree_columns) and fmap["column"].is_unique and set(fmap["group"]) <= set(FEATURE_GROUPS),
          f"{len(fmap)} inputs: " + ", ".join(f"{g} {counts.get(g, 0)}" for g in FEATURE_GROUPS)
          + f"; {int((~fmap['reads_identity']).sum())} never read the identity table")

    ident = np.where(v["has_identity"], IDENTITY_LABELS[0], IDENTITY_LABELS[1])
    t8 = group_table(v["y"], v["raw"], ident, order=list(IDENTITY_LABELS), entity=v["entity"], B=1000)
    t8.insert(0, "model", f"lgbm_{codes}")
    t8.to_csv(T / "phase2_identity_groups.csv", index=False)
    check("identity groups add up to the test month", int(t8["n"].sum()) == len(v["y"]) and int(t8["frauds"].sum()) == int(v["y"].sum()),
          f"{int(t8['n'].sum()):,} rows, {int(t8['frauds'].sum()):,} frauds")

    st4 = entity_status(fs.entity, fs.day, fs.y, v["idx"])
    st5 = entity_status(fs.entity, fs.day, fs.y, v["idx"], transaction_id=fs.transaction_id)
    t10 = group_table(v["y"], v["raw"], st5, order=list(ENTITY_STATUS_DETAIL), entity=v["entity"], B=1000)
    t10.insert(0, "model", f"lgbm_{codes}")
    t10.to_csv(T / "phase2_entity_groups_v2.csv", index=False)
    check("entity groups add up to the test month", int(t10["n"].sum()) == len(v["y"]) and int(t10["frauds"].sum()) == int(v["y"].sum()),
          f"{int(t10['n'].sum()):,} rows, {int(t10['frauds'].sum()):,} frauds")
    split_ok = all(int(t10.loc[t10["label"].isin([STATUS_NEVER_FIRST, STATUS_NEVER_HISTORY]), k].sum())
                   == int((st4 == STATUS_NEVER).sum() if k == "n" else v["y"][st4 == STATUS_NEVER].sum()) for k in ("n", "frauds"))
    check("'never seen in training' split into first transaction + earlier transactions", split_ok,
          f"{int((st4 == STATUS_NEVER).sum()):,} rows")

    old_path = T / "phase2_entity_groups.csv"
    if old_path.exists():
        old = pd.read_csv(old_path).set_index("label")
        t4 = group_table(v["y"], v["raw"], st4, order=list(ENTITY_STATUS), B=0).set_index("label")
        same = (list(old.index) == list(t4.index) and (old["n"] == t4["n"]).all() and (old["frauds"] == t4["frauds"]).all()
                and np.allclose(old["pr_auc"], t4["pr_auc"], rtol=0, atol=1e-12, equal_nan=True)
                and np.allclose(old["roc_auc"], t4["roc_auc"], rtol=0, atol=1e-12, equal_nan=True))
        check("notebook 08's four groups reproduced (n, frauds, PR-AUC, ROC-AUC)", same,
              "; ".join(f"{g}: {int(t4.loc[g, 'n']):,} rows, PR-AUC {t4.loc[g, 'pr_auc']:.4f}" for g in t4.index))
    else:
        check("notebook 08's four groups reproduced (n, frauds, PR-AUC, ROC-AUC)", False, "phase2_entity_groups.csv not found")

    report = {"model": f"lgbm_{codes}", "passed": all(c["passed"] for c in checks), "checks": checks,
              "labels_used": "test-month labels for evaluation only; entity status reads training-window labels only",
              "interval": "entity-block bootstrap, B=1000, seed 0"}
    (T / "phase2_groups_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    P2._record(spec)
    log(f"groups: {len(fmap)} inputs grouped; identity and entity tables written; "
        + ("all checks passed" if report["passed"] else "FAILED: " + ", ".join(c["check"] for c in checks if not c["passed"])))


def stage_variants(force: bool) -> None:
    """P1 step 9: the selected configuration retrained on the inputs that never read the identity table,
    same windows, seed and parameters, then compared with the selected model on the same test rows
    (all rows, and with / without an identity record). The selected model is only read."""
    codes = P2.selected_codes()
    fs = P2.dataset.load("main", codes)
    cols = transaction_only_columns(fs.builder)
    P2._fit_and_save(VARIANT, fs, force, save_model=True, columns=cols)
    T = config.TABLE_DIR
    info_sha = P2._sha256(P2.ART / VARIANT / "info.json")
    spec = comparison_spec()
    if P2._done(spec, force):
        log("variants: comparison done already")
        return
    champ, var = _test_view(fs, f"lgbm_{codes}"), _test_view(fs, VARIANT)
    rows = []
    for subset, m in (("all test rows", np.ones(len(champ["y"]), bool)), (IDENTITY_LABELS[0], champ["has_identity"]),
                      (IDENTITY_LABELS[1], ~champ["has_identity"])):
        y, e = champ["y"][m], champ["entity"][m]
        rc, rv = ranking(y, champ["raw"][m]), ranking(y, var["raw"][m])
        cc = M.bootstrap(y, champ["raw"][m], B=1000, groups=e)["pr_auc"]
        cv = M.bootstrap(y, var["raw"][m], B=1000, groups=e)["pr_auc"]
        d = paired_difference_blocks(y, var["raw"][m], champ["raw"][m], groups=e, B=1000)
        rows.append({"subset": subset, "n": rc["n"], "frauds": rc["frauds"],
                     "selected_pr_auc": rc["pr_auc"], "selected_lo": cc[0], "selected_hi": cc[1],
                     "variant_pr_auc": rv["pr_auc"], "variant_lo": cv[0], "variant_hi": cv[1],
                     "difference_variant_minus_selected": d["pr_auc"]["difference"],
                     "difference_lo": d["pr_auc"]["ci95"][0], "difference_hi": d["pr_auc"]["ci95"][1],
                     "share_resamples_variant_not_better": d["pr_auc"]["share_resamples_not_better"],
                     "selected_recall@5%": rc["recall@5%"], "variant_recall@5%": rv["recall@5%"]})
    pd.DataFrame(rows).to_csv(T / "phase2_variants.csv", index=False)
    info = json.loads((P2.ART / VARIANT / "info.json").read_text(encoding="utf-8"))
    from finguard import baseline
    report = {"variants": {VARIANT: {"inputs": len(cols), "dropped": len(fs.builder.tree_columns) - len(cols),
                                     "best_iteration": info.get("best_iteration"), "valid_pr_auc": info["valid"]["pr_auc"],
                                     "test_pr_auc": info["test"]["pr_auc"]}},
              "selected": f"lgbm_{codes}", "comparison": rows,
              "interval": "entity-block bootstrap, B=1000; paired: same entity blocks for both models",
              "environment": baseline.environment_summary(),
              "note": ("the selected model's predictions on disk were trained in the environment recorded in "
                       "requirements-lock.txt; a variant trained elsewhere is compared with them as they are"),
              "variant_info_sha256": info_sha}
    (T / "phase2_variants.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    P2._record(spec)
    a = rows[0]
    log(f"variants: transaction-only ({len(cols)} inputs) test PR-AUC {a['variant_pr_auc']:.4f} vs {a['selected_pr_auc']:.4f}; "
        f"difference {a['difference_variant_minus_selected']:+.4f} [{a['difference_lo']:+.4f}, {a['difference_hi']:+.4f}]")


STAGES = {"groups": stage_groups, "variants": stage_variants}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["all", *STAGES])
    ap.add_argument("--force", action="store_true", help="recompute this stage's own outputs (never the selected model)")
    ap.add_argument("--adopt", action="store_true", help="record fingerprints for existing outputs; runs nothing")
    a = ap.parse_args()
    if a.adopt:
        todo = {"groups": [groups_spec], "variants": [variant_spec, comparison_spec]}
        ok = True
        for name in (STAGES if a.stage == "all" else [a.stage]):
            for make in todo[name]:
                sp = make()
                done, why = FP.adopt(sp)
                ok &= done
                print(f"{sp.name}: {why}")
        raise SystemExit(0 if ok else 1)
    try:
        for name, fn in STAGES.items():
            if a.stage in ("all", name):
                fn(a.force)
    except FP.StageBlocked as exc:
        log(f"STOPPED: {exc}")
        raise SystemExit(2)
    log("P1 evaluation finished")


if __name__ == "__main__":
    main()
