"""Challenger: registry entry and alias without touching the champion, append-only registry in the
baseline check, the label policy of the batch scorer (ground truth, analyst decisions, 30-day delay),
and the read-only API endpoints. Synthetic data; no training."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from finguard import baseline, batch, config, registry


@pytest.fixture
def reg_file(tmp_path, monkeypatch):
    f = tmp_path / "artifacts" / "registry.json"
    f.parent.mkdir(parents=True)
    champ = {"model_id": "lgbm_numeric-v1", "name": "lgbm_numeric", "model_file": "artifacts/phase2/lgbm_numeric/model.txt",
             "model_sha256": "47eb", "data_manifest_sha256": "6fe6", "code": "src:b826", "best_iteration": 2638, "gate": {"passed": True}}
    f.write_text(json.dumps({"models": [champ], "aliases": {"champion": "lgbm_numeric-v1"}, "history": []}))
    monkeypatch.setattr(registry, "REGISTRY", f)
    monkeypatch.setattr(config, "ROOT", tmp_path)
    return f


def _package(tmp_path):
    d = tmp_path / "artifacts" / "challengers" / "label_history_30d"
    d.mkdir(parents=True)
    (d / "model.txt").write_bytes(b"tree\n")
    (d / "bundle.pkl").write_bytes(b"bundle")
    (d / "manifest.json").write_text(json.dumps({"params": {"num_leaves": 127}, "best_iteration": 505, "metrics": {},
                                                 "experiment_run": "label_history_30d-x", "features": {"label_delay_days": 30},
                                                 "caveats": ["c"]}))
    return d


def test_register_challenger_leaves_the_champion_alone(reg_file, tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "_environment", lambda: None)
    d = _package(tmp_path)
    e = registry.register_package(d, "lgbm_label_history_30d")
    assert e["model_id"] == "lgbm_label_history_30d-v1" and e["gate"] is None
    assert registry.register_package(d, "lgbm_label_history_30d")["model_id"] == e["model_id"]     # idempotent
    with pytest.raises(ValueError):
        registry.set_challenger(e["model_id"], "")
    reg = registry.set_challenger(e["model_id"], "project owner")
    assert reg["aliases"] == {"champion": "lgbm_numeric-v1", "challenger": "lgbm_label_history_30d-v1"}
    with pytest.raises(ValueError, match="is the champion"):
        registry.set_challenger("lgbm_numeric-v1", "x")
    with pytest.raises(RuntimeError, match="no passing gate"):                                       # promotion still gated
        registry.promote(e["model_id"], "champion", "someone")
    registry.record_gate(e["model_id"], {"passed": False})
    assert registry.load()["aliases"]["champion"] == "lgbm_numeric-v1"


def test_baseline_accepts_registry_appends_only(reg_file, tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "_environment", lambda: None)
    old = baseline.model_identifiers(tmp_path)
    registry.set_challenger(registry.register_package(_package(tmp_path), "lgbm_label_history_30d")["model_id"], "owner")
    assert baseline.registry_appended(old, tmp_path)
    reg = json.loads(reg_file.read_text())
    reg["models"][0]["best_iteration"] = 9                                                          # champion entry edited
    reg_file.write_text(json.dumps(reg))
    assert not baseline.registry_appended(old, tmp_path)
    reg["models"][0]["best_iteration"] = 2638
    reg["aliases"]["champion"] = "lgbm_label_history_30d-v1"                                       # champion swapped
    reg_file.write_text(json.dumps(reg))
    assert not baseline.registry_appended(old, tmp_path)


def _hist_batch():
    day = 86_400.0
    hist = pd.DataFrame({config.KEY: [1, 2, 3, 4], config.TIME: [0.0, 1 * day, 2 * day, 3 * day], "card1": 1000.0, "addr1": 10.0,
                         "D1": [0.0, 1.0, 2.0, 3.0], "TransactionAmt": 10.0, "DeviceInfo": pd.NA, "P_emaildomain": pd.NA,
                         batch.LABEL: pd.array([1, 0, pd.NA, pd.NA], dtype="Int8")})
    bt = pd.DataFrame({config.KEY: [10, 11], config.TIME: [40 * day, 45 * day], "card1": 1000.0, "addr1": 10.0,
                       "D1": [40.0, 45.0], "TransactionAmt": 10.0, "DeviceInfo": pd.NA, "P_emaildomain": pd.NA})
    return hist, bt                                                                    # one proxy entity (first seen day 0)


def test_label_policy_ground_truth_then_analyst_decisions():
    hist, bt = _hist_batch()
    f, used = batch.label_view(hist, bt, 30)
    assert f["lab_known_txn"].tolist() == [4, 4] and f["lab_known_fraud"].tolist() == [1, 1]
    f2, used2 = batch.label_view(hist, bt, 30, feedback={3: 1, 1: 0, 99: 1})                       # 1 has ground truth: kept
    assert f2["lab_known_fraud"].tolist() == [2, 2] and used2["analyst_confirmed_fraud_used"] == 1
    assert used2["ground_truth_labels"] == 2 and used2["analyst_labels_used"] == 1
    f3, _ = batch.label_view(hist, bt, 60)                                                         # nothing is 60 days old
    assert f3["lab_known_txn"].tolist() == [0, 0]


def test_feedback_labels_latest_decision_wins(tmp_path):
    from finguard.agents.case_store import CaseStore
    store = CaseStore(tmp_path / "case_store.sqlite")
    with store._db() as db:
        for cid, tid in (("c1", 10), ("c2", 11), ("c3", 12)):
            db.execute("INSERT INTO cases (case_id, created_at, transaction_id, request, status, report_json) "
                       "VALUES (?, '2026-12-15', ?, 'r', 'draft', '{}')", (cid, tid))
    store.record_decision("c1", "confirmed_fraud", "analyst")
    store.record_decision("c2", "confirmed_fraud", "analyst")
    store.record_decision("c2", "false_positive", "analyst")
    store.record_decision("c3", "inconclusive", "analyst")
    assert batch.feedback_labels(tmp_path / "case_store.sqlite") == {10: 1, 11: 0}
    assert batch.feedback_labels(tmp_path / "missing.sqlite") == {}


def test_challenger_endpoints(reg_file, tmp_path, monkeypatch):
    from finguard import challenger
    from finguard.api.service import ApiError, Service
    monkeypatch.setattr(registry, "_environment", lambda: None)
    monkeypatch.setattr(challenger, "REPORT_ROOT", tmp_path / "reports" / "challenger")
    svc = SimpleNamespace()
    with pytest.raises(ApiError):
        Service.get_challenger(svc)                                                                # no alias yet
    registry.set_challenger(registry.register_package(_package(tmp_path), "lgbm_label_history_30d")["model_id"], "owner")
    out = Service.get_challenger(svc)
    assert out["challenger"]["model_id"] == "lgbm_label_history_30d-v1" and out["champion"] == "lgbm_numeric-v1"
    assert out["served"] is False and out["gate"] is None and out["shadow"] is None
    run = challenger.REPORT_ROOT / "label_history_30d" / "shadow-label_history_30d-1"
    run.mkdir(parents=True)
    pd.DataFrame({"TransactionID": [3663549], "day": [213], "champion_probability": [0.02], "champion_band": ["Low"],
                  "challenger_probability": [0.4], "challenger_band": ["High"]}).to_csv(run / "scores.csv.gz", index=False)
    (run / "summary.json").write_text(json.dumps({"run_id": run.name, "champion": {"model_version": "lgbm_numeric-v1"},
                                                  "challenger": {"model_version": "lgbm_label_history_30d-v1"}}))
    t = Service.challenger_transaction(svc, 3663549)
    assert t["champion"]["band"] == "Low" and t["challenger"]["band"] == "High" and t["served"] == "champion"
    with pytest.raises(ApiError):
        Service.challenger_transaction(svc, 1)


def test_promotion_needs_attested_manual_checks_and_an_online_path_and_can_roll_back(reg_file, tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "_environment", lambda: None)
    monkeypatch.setattr(registry, "_mlflow_register", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no MLflow")))
    monkeypatch.setattr(registry, "_mlflow_alias", lambda *a, **k: None)
    e = registry.register_package(_package(tmp_path), "lgbm_label_history_30d")
    registry.set_challenger(e["model_id"], "owner")
    registry.record_gate(e["model_id"], {"passed": True, "manual_checks_open": ["M1"], "manual_checks": {"M1": "label delay"}})
    with pytest.raises(RuntimeError, match="open manual gate checks"):
        registry.promote(e["model_id"], "champion", "approver")
    with pytest.raises(ValueError):
        registry.attest(e["model_id"], "M1", "", "ref")
    with pytest.raises(ValueError, match="not an open manual check"):
        registry.attest(e["model_id"], "M9", "ops lead", "ref")
    registry.attest(e["model_id"], "M1", "operations lead", "ticket OPS-123")
    registry.record_gate(e["model_id"], {"passed": True, "manual_checks_open": ["M1"]})             # gate re-run keeps it
    assert registry.open_manual_checks(registry.load()["models"][1]) == []
    with pytest.raises(RuntimeError, match="batch only"):                                            # label-history model
        registry.promote(e["model_id"], "champion", "approver")
    assert registry.load()["aliases"]["champion"] == "lgbm_numeric-v1"
    # a servable model: promotion keeps the previous champion, rollback restores it
    reg = registry.load()
    reg["models"][1].pop("serving"); reg["models"][1]["features"] = {}
    registry.save(reg)
    registry.promote(e["model_id"], "champion", "approver")
    reg = registry.load()
    assert reg["aliases"]["champion"] == e["model_id"] and reg["history"][-1]["previous"] == "lgbm_numeric-v1"
    registry.rollback("champion", "approver")
    reg = registry.load()
    assert reg["aliases"]["champion"] == "lgbm_numeric-v1" and reg["history"][-1]["event"] == "rollback"
    with pytest.raises(RuntimeError, match="nothing to roll back"):
        registry.rollback("champion", "approver")


def test_served_bundle_follows_the_champion_alias_and_rollback(reg_file, tmp_path, monkeypatch):
    from finguard.serving import scorer as S
    monkeypatch.setattr(registry, "_environment", lambda: None)
    monkeypatch.setattr(registry, "_mlflow_alias", lambda *a, **k: None)
    assert S.served_bundle() == S.ART / "model_bundle.pkl"                       # champion lgbm_numeric-v1: the Phase 2 bundle
    e = registry.register_package(_package(tmp_path), "lgbm_label_history_30d")
    registry.record_gate(e["model_id"], {"passed": True, "manual_checks_open": ["M1"]})
    registry.attest(e["model_id"], "M1", "operations lead", "ticket OPS-1")
    registry.set_serving(e["model_id"], True, {"check": "G10", "max_abs_raw_difference": 0.0})
    registry.promote(e["model_id"], "champion", "approver")
    assert S.served_bundle() == tmp_path / "artifacts" / "challengers" / "label_history_30d" / "bundle.pkl"
    assert S.served_bundle(tmp_path / "elsewhere") == tmp_path / "elsewhere" / "model_bundle.pkl"   # explicit dirs unchanged
    registry.rollback("champion", "approver")
    assert S.served_bundle() == S.ART / "model_bundle.pkl"


def test_revoke_reopens_a_manual_check_and_serving_flag_decides_batch_only(reg_file, tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "_environment", lambda: None)
    e = registry.register_package(_package(tmp_path), "lgbm_label_history_30d")
    registry.record_gate(e["model_id"], {"passed": True, "manual_checks_open": ["M1"]})
    registry.attest(e["model_id"], "M1", "Full Name, Role", "reference to their written confirmation")
    entry = registry.revoke(e["model_id"], "M1", "data scientist", "placeholder text, no confirmation from operations")
    assert registry.open_manual_checks(entry) == ["M1"]
    assert [h["event"] for h in registry.load()["history"]][-2:] == ["attest", "revoke_attestation"]
    with pytest.raises(ValueError):
        registry.revoke(e["model_id"], "M1", "x", "again")
    assert registry.batch_only(registry.load()["models"][1])                      # registered as batch-only
    registry.set_serving(e["model_id"], True, {"check": "G10"})
    assert not registry.batch_only(registry.load()["models"][1])
    legacy = {"features": {"label_delay_days": 30}}                                 # entries registered before the flag
    assert registry.batch_only(legacy) and not registry.batch_only(legacy | {"serving": {"online": True}})


def test_score_endpoint_uses_the_history_store_and_never_appends(tmp_path, monkeypatch):
    from finguard.api.service import ApiError, Service
    seen = {}

    class Hist:
        manifest = {"time_origin_seconds": 0.0}

        def row_frame(self, fields):
            if fields.get("TransactionAmt", 1) <= 0:
                raise ValueError("TransactionAmt must be positive")
            return pd.DataFrame([{config.KEY: fields["TransactionID"], config.TIME: fields["TransactionDT"]}])

        def rows_for(self, row):
            return pd.DataFrame([{config.KEY: 1, config.TIME: 0.0, batch.LABEL: 1}])

    class Sc:
        labels_used = {"ground_truth_labels": 1}

        def score_transaction(self, row, history, explain=True):
            seen["history_cols"] = list(history.columns)
            return {"score": 42.0, "band": "High", "model_version": "m", "reasons": []}

    svc = SimpleNamespace(world=SimpleNamespace(ctx=SimpleNamespace(scorer=Sc())), _online=Hist())
    r = Service.score(svc, {"transaction": {"TransactionID": 3663549, "TransactionDT": 18403224.0, "TransactionAmt": 31.95}})
    assert r["score"] == 42.0 and r["appended_to_history"] is False and r["entity_earlier_transactions"] == 1
    assert batch.LABEL in seen["history_cols"]                                       # labels reach the scorer
    with pytest.raises(ApiError) as e:
        Service.score(svc, {"transaction": {"TransactionID": 1, "TransactionDT": 1.0, "TransactionAmt": -5}})
    assert e.value.status == 400
