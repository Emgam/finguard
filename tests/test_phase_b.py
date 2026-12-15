"""Phase B: feature-group registry, experiment runs (run IDs, saved configuration, never overwritten),
the entity-holdout protocol and the point-in-time evaluation groups. Synthetic data; LightGBM stubbed."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

import _synthetic
from finguard import experiments as X
from finguard import phase2, split
from finguard.features.build import FeatureBuilder
from test_p0_reproducibility import _Booster


@pytest.fixture(scope="module")
def built():
    df = _synthetic.frame(n=1500, days=60)
    b = FeatureBuilder(fit_days=(0, 40)).fit(df)
    b.transform(df)
    return b


def test_column_sets_follow_the_groups(built):
    sets = X.column_sets(built)
    full = sets["full"]
    assert full == built.tree_columns
    m = X.E.feature_sources(built).set_index("column")
    assert set(sets["transaction_only"]) == set(m.index[m["group"] == "transaction"])
    for k in ("transaction_identity", "transaction_entity", "transaction_missingness"):
        assert set(sets["transaction_only"]) < set(sets[k]) <= set(full)
        assert [c for c in full if c in set(sets[k])] == sets[k]                # model column order kept
    assert not m.loc[sets["full_without_identity"], "reads_identity"].any()
    assert not any(c.startswith("entity_") for c in sets["full_without_entity"])
    ov = X.overlap_report(built)
    assert "entity_n_devices" in ov["entity_features_reading_identity"]


def _world(tmp_path, monkeypatch, n_per_day=10):
    rs = np.random.RandomState(0)
    day = np.repeat(np.arange(182), n_per_day)
    n = len(day)
    m = split.masks(day)
    builder = FeatureBuilder(fit_days=(0, 40)).fit(_synthetic.frame(n=800, days=60))
    builder.transform(_synthetic.frame(n=800, days=60))
    cols = builder.tree_columns
    ent = np.array([None if i % 17 == 0 else f"e{i % 300}" for i in range(n)], dtype=object)
    fs = SimpleNamespace(scheme="main", y=(rs.rand(n) < 0.1).astype("int8"), day=day, masks=m, builder=builder, entity=ent,
                         transaction_id=np.arange(n) + 1, columns=cols, categorical=[], X=rs.rand(n, len(cols)).astype("float32"))
    monkeypatch.setattr(X, "EXP_DIR", tmp_path / "experiments")
    monkeypatch.setattr(X, "REPORT_DIR", tmp_path / "reports")
    monkeypatch.setattr(X.dataset, "load", lambda scheme, codes: fs)
    monkeypatch.setattr(X.dataset, "PROCESSED_DIR", tmp_path / "processed")
    seen = []

    def train(fs_, columns=None, params=None, train_mask=None, log_every=0, **kw):
        seen.append({"columns": columns, "params": params, "train_mask": train_mask, **kw})
        return SimpleNamespace(booster=_Booster(), columns=columns, categorical=[], params=params, best_iteration=3, seconds=0.0)
    monkeypatch.setattr(X.lgbm, "train", train)
    monkeypatch.setattr(phase2, "_score_split", lambda model, fs_: {
        "valid_idx": np.flatnonzero(m["valid"]), "valid_raw": rs.randn(int(m["valid"].sum())),
        "test_idx": np.flatnonzero(m["test"]), "test_raw": rs.randn(int(m["test"].sum()))})
    return fs, seen


def test_run_saves_config_first_and_never_overwrites(tmp_path, monkeypatch):
    fs, seen = _world(tmp_path, monkeypatch)
    r1 = X.run("transaction_only")
    r2 = X.run("transaction_only")
    assert r1 != r2 and r1.startswith("transaction_only-")
    d = X.EXP_DIR / r2
    cfg = json.loads((d / "config.json").read_text())
    assert cfg["status"] == "finished" and cfg["experiment"]["columns"] == "transaction_only"
    assert cfg["n_features"] == len(X.column_sets(fs.builder)["transaction_only"]) == len(seen[0]["columns"])
    assert set(cfg["outputs"]) == {"model.txt", "preds.npz", "info.json", "columns.json"}
    assert X.latest_run("transaction_only").name == r2
    runs = (X.REPORT_DIR / "runs.csv").read_text().splitlines()
    assert len(runs) == 3 and r1 in runs[1] and r2 in runs[2]                  # header + two runs, appended


def test_class_weight_uses_training_rows_only(tmp_path, monkeypatch):
    fs, seen = _world(tmp_path, monkeypatch)
    X.run("class_weighted")
    y = fs.y[fs.masks["train"]]
    assert seen[-1]["params"]["scale_pos_weight"] == pytest.approx((y == 0).sum() / (y == 1).sum())


def test_entity_holdout_removes_test_entities_from_training(tmp_path, monkeypatch):
    fs, seen = _world(tmp_path, monkeypatch)
    X.run("holdout_full")
    tm = seen[-1]["train_mask"]
    test_ents = {e for e in fs.entity[fs.masks["test"]] if e is not None}
    assert tm.sum() < fs.masks["train"].sum() and not (tm & ~fs.masks["train"]).any()
    assert not any(e in test_ents for e in fs.entity[tm] if e is not None)
    assert any(e is None for e in fs.entity[tm])                                # rows without a key stay


def test_latest_run_ignores_unfinished_runs(tmp_path, monkeypatch):
    _world(tmp_path, monkeypatch)
    rid = X.run("regularized")
    crashed = X.EXP_DIR / "regularized-29991231T000000-deadbeef"
    crashed.mkdir()
    (crashed / "config.json").write_text(json.dumps({"status": "running"}))
    assert X.latest_run("regularized").name == rid


def _ctx(rs, n_valid=3000, n_test=3000):
    """A synthetic evaluation context: labels and point-in-time entity status for both months."""
    st_v = rs.choice([X.E.STATUS_KNOWN, X.E.STATUS_KNOWN_FRAUD, X.E.STATUS_NEVER_FIRST, X.E.STATUS_NEVER_HISTORY], n_valid)
    st_t = rs.choice(list(X.ENTITY_GROUPS), n_test)
    return {"valid": {"rows": np.arange(n_valid), "y": (rs.rand(n_valid) < 0.08).astype(int), "entity_status": st_v},
            "test": {"rows": np.arange(n_valid, n_valid + n_test), "y": (rs.rand(n_test) < 0.08).astype(int), "entity_status": st_t}}


def test_hybrid_routes_by_status_known_at_prediction_time(tmp_path, monkeypatch):
    rs = np.random.RandomState(4)
    ctx = _ctx(rs)
    monkeypatch.setattr(X, "EXP_DIR", tmp_path / "experiments")
    monkeypatch.setattr(X, "REPORT_DIR", tmp_path / "reports")
    monkeypatch.setattr(X, "context", lambda codes="numeric": ctx)
    v, t = ctx["valid"], ctx["test"]
    a = {"valid_idx": v["rows"], "test_idx": t["rows"], "valid_raw": rs.randn(3000) + 2 * v["y"], "test_raw": rs.randn(3000) + 2 * t["y"]}
    b = {"valid_idx": v["rows"], "test_idx": t["rows"], "valid_raw": -a["valid_raw"], "test_raw": -a["test_raw"]}   # anti-correlated
    monkeypatch.setattr(X, "predictions", lambda name: ({X.BASELINE: a, "full_without_entity": b}[name], name))
    rid = X.run("hybrid_entity_routing")
    with np.load(X.EXP_DIR / rid / "preds.npz") as z:
        h = {k: z[k] for k in z.files}
    known = np.isin(t["entity_status"], [X.E.STATUS_KNOWN, X.E.STATUS_KNOWN_FRAUD])
    # inside each route the order is the routed model's own order
    assert np.array_equal(np.argsort(h["test_raw"][known], kind="stable"), np.argsort(a["test_raw"][known], kind="stable"))
    assert np.array_equal(np.argsort(h["test_raw"][~known], kind="stable"), np.argsort(b["test_raw"][~known], kind="stable"))
    info = json.loads((X.EXP_DIR / rid / "info.json").read_text())
    assert info["rows_routed_to_first"]["test"] == int(known.sum())
    cfg = json.loads((X.EXP_DIR / rid / "config.json").read_text())
    assert cfg["status"] == "finished" and cfg["components"] == {X.BASELINE: X.BASELINE, "full_without_entity": "full_without_entity"}


def test_selection_rule_uses_validation_only(tmp_path, monkeypatch):
    import pandas as pd
    monkeypatch.setattr(X, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(X, "_latency_ms_per_10k", lambda name, ctx: 1.0)
    base = {"experiment": X.BASELINE, "n_features": 473, "valid_pr_auc": 0.659, "valid_pr_auc_never_seen": 0.40, "test_pr_auc": 0.58}
    rows = [base,
            {"experiment": "better_valid_worse_unseen", "valid_pr_auc": 0.670, "valid_pr_auc_never_seen": 0.38, "test_pr_auc": 0.60},
            {"experiment": "small_gain", "valid_pr_auc": 0.662, "valid_pr_auc_never_seen": 0.41, "test_pr_auc": 0.62},
            {"experiment": "qualifies", "valid_pr_auc": 0.665, "valid_pr_auc_never_seen": 0.396, "test_pr_auc": 0.57}]
    cols = ["test_pr_auc_lo", "test_pr_auc_hi", "test_diff_vs_baseline", "test_diff_lo", "test_diff_hi", "test_pr_auc_never_seen",
            "test_precision@1%", "test_recall@5%", "test_brier_calibrated", "test_ece_calibrated"]
    t = pd.DataFrame(rows).assign(**{c: 0.0 for c in cols}).fillna({"n_features": 10})
    t.to_csv(tmp_path / "feature_groups.csv", index=False)
    r = X.selection(("feature_groups",), ctx={})
    q = {row["experiment"]: row["qualifies"] for row in r["table"]}
    assert q == {X.BASELINE: False, "better_valid_worse_unseen": False, "small_gain": False, "qualifies": True}
    assert r["decision"] == "qualifies"                    # chosen on validation although its test PR-AUC is the lowest


def _table(n=3000, days=90, seed=5):
    import pandas as pd
    rs = np.random.RandomState(seed)
    t = np.sort(rs.randint(0, days * 86_400, n)).astype("float64")
    return pd.DataFrame({"TransactionID": np.arange(n) + 1, "TransactionDT": t,
                         "card1": rs.choice([1000.0, 1001.0, 1002.0, np.nan], n, p=[.4, .3, .25, .05]),
                         "addr1": rs.choice([10.0, 11.0], n), "D1": np.floor(t / 86_400) % 3,
                         "isFraud": (rs.rand(n) < 0.2).astype("int8"), "TransactionAmt": rs.choice([10.0, 25.5, 99.0], n),
                         "ProductCD": rs.choice(["W", "C", "H"], n), "C1": rs.randint(0, 5, n).astype("float32"),
                         "C13": rs.randint(0, 9, n).astype("float32"), "C14": rs.randint(0, 3, n).astype("float32")})


def test_label_history_uses_only_labels_older_than_the_delay():
    tab = _table()
    f = X.label_history(tab, delay_days=30)
    cut = 60 * 86_400
    rows = np.flatnonzero(tab["TransactionDT"] >= cut)                  # rows on day 60 or later
    tab2 = tab.copy()
    recent = tab2["TransactionDT"] > cut - 30 * 86_400                    # every label younger than 30 days before day 60
    tab2.loc[recent, "isFraud"] = 1 - tab2.loc[recent, "isFraud"]
    f2 = X.label_history(tab2, delay_days=30)
    first = rows[:20]                                                    # rows right at day 60 see only labels <= day 30
    assert np.allclose(f.iloc[first].to_numpy(), f2.iloc[first].to_numpy(), equal_nan=True)
    # brute force on a sample: count earlier fraud of the same entity at least 30 days old
    from finguard.features.proxy_entity import build_proxy_entity
    key = build_proxy_entity(tab)
    for i in np.random.RandomState(0).choice(len(tab), 200, replace=False):
        if pd_isna(key.iloc[i]):
            assert np.isnan(f.iloc[i]["lab_known_fraud"])
            continue
        m = (key == key.iloc[i]).fillna(False).to_numpy(dtype=bool) & (tab["TransactionDT"].to_numpy() <= tab["TransactionDT"].iloc[i] - 30 * 86_400)
        assert f.iloc[i]["lab_known_txn"] == m.sum() and f.iloc[i]["lab_known_fraud"] == tab["isFraud"].to_numpy()[m].sum()


def pd_isna(v):
    import pandas as pd
    return pd.isna(v)


def test_entity_aggregates_are_causal():
    tab = _table()
    f = X.entity_aggregates(tab)
    k = 2000
    tab2 = tab.copy()
    later = np.arange(len(tab)) > k
    tab2.loc[later, ["TransactionAmt", "C1", "C13", "C14"]] = 777.0               # change every later transaction
    tab2.loc[later, "ProductCD"] = "R"
    f2 = X.entity_aggregates(tab2)
    assert np.allclose(f.iloc[: k + 1].to_numpy(), f2.iloc[: k + 1].to_numpy(), equal_nan=True)
    assert not np.allclose(f.iloc[k + 1:].to_numpy(), f2.iloc[k + 1:].to_numpy(), equal_nan=True)
    assert set(f.columns) >= {"agg_amt_z", "agg_same_amt_prev", "agg_dC1", "card1_txn_24h", "card1_n_entities"}
