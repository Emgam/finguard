"""P1 (evaluation): input groups, metrics by identity presence and proxy-entity status, the
block-paired difference, and the transaction-only variant stage. Synthetic data only; no training."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

import _synthetic
from finguard import phase2, split
from finguard import stage_outputs as SO
from finguard.features.build import FeatureBuilder
from test_p0_reproducibility import _Booster, sha

from finguard import phase2_eval as E
from finguard.evaluation import metrics as M
from finguard.phase2_eval import FEATURE_GROUPS, feature_sources, transaction_only_columns


@pytest.fixture(scope="module")
def built():
    df = _synthetic.frame(n=1500, days=60)
    b = FeatureBuilder(fit_days=(0, 40)).fit(df)
    b.transform(df)                                         # sets columns_
    return b


def test_every_input_is_in_exactly_one_group(built):
    m = feature_sources(built)
    assert list(m["column"]) == built.tree_columns and m["column"].is_unique
    assert set(m["group"]) <= set(FEATURE_GROUPS)
    g = dict(zip(m["column"], m["group"]))
    r = dict(zip(m["column"], m["reads_identity"]))
    assert g["TransactionAmt"] == "transaction" and not r["TransactionAmt"]
    assert g["has_identity"] == "identity" and r["has_identity"] and g["DeviceType"] == "identity"
    assert g["entity_n_devices"] == "entity" and r["entity_n_devices"]           # counts DeviceInfo
    assert g["entity_prev_txn"] == "entity" and not r["entity_prev_txn"]
    assert g["n_missing"] == "missingness" and r["n_missing"]                    # counts identity NaNs too
    for c in m["column"]:
        if c.startswith("block_present_"):
            first = built.blocks_[int(c.rsplit("_", 1)[1]) - 1][0]
            assert r[c] == (first.startswith("id_") or first in ("DeviceType", "DeviceInfo"))


def test_transaction_only_columns_never_read_identity(built):
    cols = transaction_only_columns(built)
    m = feature_sources(built).set_index("column")
    assert cols and not m.loc[cols, "reads_identity"].any()
    assert not any(c.startswith("id_") or c in ("has_identity", "DeviceType", "freq_device", "entity_n_devices") for c in cols)


def test_entity_status_four_and_five_groups():
    #            train (day 10)          valid (130)   test (160 ...)
    entity = np.array(["a", "b", None, "c", "d", "a", "b", "c", "e", None, "e"], dtype=object)
    day = np.array([10, 10, 10, 130, 10, 160, 160, 160, 160, 160, 170])
    y = np.array([1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1])
    tid = np.arange(len(entity)) + 100
    rows = np.flatnonzero(day >= 152)                         # a, b, c, e, None, e
    st4 = E.entity_status(entity, day, y, rows)
    assert list(st4) == [E.STATUS_KNOWN_FRAUD, E.STATUS_KNOWN, E.STATUS_NEVER, E.STATUS_NEVER, E.STATUS_NO_KEY, E.STATUS_NEVER]
    st5 = E.entity_status(entity, day, y, rows, transaction_id=tid)
    # c was seen in the validation month; the first e is its first transaction; the second e is not
    assert list(st5) == [E.STATUS_KNOWN_FRAUD, E.STATUS_KNOWN, E.STATUS_NEVER_HISTORY, E.STATUS_NEVER_FIRST,
                         E.STATUS_NO_KEY, E.STATUS_NEVER_HISTORY]
    y2 = y.copy()
    y2[rows] = 1 - y2[rows]                                   # test labels are never read
    assert list(E.entity_status(entity, day, y2, rows, transaction_id=tid)) == list(st5)


def test_group_table_counts_shares_and_degenerate_groups():
    rs = np.random.RandomState(0)
    y = (rs.rand(400) < 0.2).astype(int)
    s = y + rs.randn(400)
    labels = np.where(np.arange(400) < 300, "big", "small")
    labels[-5:] = "tiny"
    y[-5:] = 0                                                # a group without frauds
    t = E.group_table(y, s, labels, order=["big", "small", "tiny", "absent"], entity=np.arange(400), B=50)
    assert list(t["label"]) == ["big", "small", "tiny", "absent"]
    assert t["n"].sum() == 400 and t["frauds"].sum() == y.sum()
    assert np.isnan(t.loc[2, "pr_auc"]) and t.loc[3, "n"] == 0
    assert t.loc[0, "lo"] <= t.loc[0, "pr_auc"] <= t.loc[0, "hi"] and "entity-block" in t.loc[0, "interval"]


def test_block_paired_difference():
    rs = np.random.RandomState(1)
    y = (rs.rand(600) < 0.1).astype(int)
    a = y + rs.randn(600)
    same = E.paired_difference_blocks(y, a, a.copy(), groups=np.arange(600) // 3, B=100)
    assert same["pr_auc"]["difference"] == 0 and same["pr_auc"]["ci95"] == (0.0, 0.0)
    worse = E.paired_difference_blocks(y, rs.randn(600), a, groups=np.arange(600) // 3, B=100)
    assert worse["pr_auc"]["ci95"][1] < 0 and worse["pr_auc"]["resampling"] == "entity blocks"
    assert "resampling" not in M.paired_difference(y, a, a, B=10)["pr_auc"]        # the row version is untouched


def _groups_world(tmp_path, monkeypatch):
    """Synthetic labelled period with a real FeatureBuilder, saved predictions and notebook 08's table."""
    import pandas as pd
    from finguard import config as C
    rs = np.random.RandomState(3)
    day = np.repeat(np.arange(182), 8)
    m = split.masks(day)
    n = len(day)
    entity = np.array([None if i % 13 == 0 else f"e{i % 97}" for i in range(n)], dtype=object)
    y = (rs.rand(n) < 0.1).astype("int8")
    has_id = (rs.rand(n) < 0.3).astype("float32")
    raw = rs.randn(n) + 1.5 * y
    builder = FeatureBuilder(fit_days=(0, 40)).fit(_synthetic.frame(n=800, days=60))
    builder.transform(_synthetic.frame(n=800, days=60))
    fs = SimpleNamespace(scheme="main", y=y, day=day, masks=m, builder=builder, entity=entity, transaction_id=np.arange(n) + 1000,
                         columns=["has_identity"], X=has_id[:, None])
    monkeypatch.setattr(phase2, "ART", tmp_path / "art")
    monkeypatch.setattr(C, "TABLE_DIR", tmp_path / "tables")
    (tmp_path / "art" / "lgbm_numeric").mkdir(parents=True)
    (tmp_path / "tables").mkdir()
    (tmp_path / "art" / "selection.json").write_text(json.dumps({"codes_as": "numeric"}))
    te, va = np.flatnonzero(m["test"]), np.flatnonzero(m["valid"])
    np.savez_compressed(tmp_path / "art" / "lgbm_numeric" / "preds.npz", valid_idx=va, valid_raw=raw[va], test_idx=te, test_raw=raw[te])
    monkeypatch.setattr(phase2.dataset, "load", lambda scheme, codes: fs)
    st4 = E.entity_status(entity, day, y, te)
    old = E.group_table(y[te], raw[te], st4, order=list(E.ENTITY_STATUS), B=20)       # stands in for notebook 08's table
    old.drop(columns=[c for c in old.columns if "@" in c or c == "interval"]).to_csv(tmp_path / "tables" / "phase2_entity_groups.csv", index=False)
    return fs, tmp_path / "tables"


def test_groups_stage_writes_new_tables_and_reproduces_the_old_one(tmp_path, monkeypatch):
    fs, T = _groups_world(tmp_path, monkeypatch)
    old_sha = sha(T / "phase2_entity_groups.csv")
    E.stage_groups(force=False)
    r = json.loads((T / "phase2_groups_check.json").read_text())
    assert r["passed"], [c for c in r["checks"] if not c["passed"]]
    assert SO.complete(T, SO.GROUPS_OUTPUTS) and sha(T / "phase2_entity_groups.csv") == old_sha
    import pandas as pd
    t = pd.read_csv(T / "phase2_entity_groups_v2.csv")
    assert list(t["label"]) == list(E.ENTITY_STATUS_DETAIL) and t["n"].sum() == int(fs.masks["test"].sum())


def test_variants_stage_trains_only_on_transaction_inputs(tmp_path, monkeypatch):
    fs, T = _groups_world(tmp_path, monkeypatch)
    seen = {}
    monkeypatch.setattr(phase2, "_track", lambda name: None)

    def train(fs_, columns=None, **kw):
        seen["columns"] = columns
        return SimpleNamespace(booster=_Booster(), columns=columns, categorical=[], params={"seed": 42}, best_iteration=5,
                               seconds=0.0, valid_curve=[])
    monkeypatch.setattr(phase2.lgbm, "train", train)
    te, va = np.flatnonzero(fs.masks["test"]), np.flatnonzero(fs.masks["valid"])
    rs = np.random.RandomState(9)
    monkeypatch.setattr(phase2, "_score_split", lambda model, fs_: {"valid_idx": va, "valid_raw": rs.randn(len(va)),
                                                                    "test_idx": te, "test_raw": rs.randn(len(te))})
    E.stage_variants(force=False)
    assert seen["columns"] == transaction_only_columns(fs.builder)
    import pandas as pd
    t = pd.read_csv(T / "phase2_variants.csv")
    assert list(t["subset"]) == ["all test rows", "with an identity record", "without an identity record"]
    assert t.loc[0, "n"] == len(te)
    assert (tmp_path / "art" / "variant_transaction_only" / "model.txt").exists()
    assert not (tmp_path / "art" / "lgbm_numeric" / "model.txt").exists()                # the selected model is only read


def test_p1_leaves_the_recorded_dvc_stages_untouched():
    """P1 code and outputs are outside every dependency and output of the stages that built the champion,
    so adding P1 never makes `dvc status` report them as changed (and `dvc repro` never retrains them)."""
    import yaml
    from finguard import config as C
    stages = yaml.safe_load((C.ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    p1 = {"groups", "variants"}
    files = ["src/finguard/phase2_eval.py", *(f"reports/tables/{f}" for f in [*SO.GROUPS_OUTPUTS, *SO.VARIANTS_OUTPUTS]),
             "artifacts/phase2/variant_transaction_only/model.txt"]
    for name, st in stages.items():
        if name in p1:
            continue
        paths = list(st.get("deps", [])) + [o if isinstance(o, str) else next(iter(o))
                                             for k in ("outs", "metrics", "plots") for o in st.get(k, [])]
        for p in paths:
            for f in files:
                assert not (f == p or f.startswith(p.rstrip("/") + "/")), f"stage {name}: {p} contains {f}"
    for name in p1:
        assert "finguard.phase2_eval" in stages[name]["cmd"] and "src/finguard/phase2_eval.py" in stages[name]["deps"]
