"""Phase A: stage fingerprints (integrity, configuration, upstream, code), baseline protection,
adoption of existing outputs, and the calibration report of the pipeline-built serving bundle."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from finguard import fingerprint as FP
from finguard import phase2
from finguard.models import bundle, calibration

OUT = {"info.json": ("json", ("valid",)), "preds.npz": ("npz", ("test_raw",))}


def _stage(tmp_path, **kw) -> FP.Stage:
    d = tmp_path / "stage"
    d.mkdir(exist_ok=True)
    up = tmp_path / "upstream.bin"
    if not up.exists():
        up.write_bytes(b"features v1")
    return FP.Stage(kw.pop("name", "demo"), d, OUT, config=kw.pop("config", {"seed": 42, "lr": 0.05}),
                    upstream=[up], code=["finguard.models.calibration"], **kw)


def _write(st: FP.Stage, value: float = 0.5) -> None:
    (st.directory / "info.json").write_text(json.dumps({"valid": value}))
    np.savez_compressed(st.directory / "preds.npz", test_raw=np.arange(3) * value)


def _rel(st: FP.Stage, name: str) -> str:
    return FP._rel(st.directory / name)


# --------------------------------------------------------------------------- when a stage reruns
def test_rerun_rules(tmp_path):
    st = _stage(tmp_path)
    assert FP.status(st) == (False, "incomplete (missing info.json; missing preds.npz)")
    _write(st)
    skip, why = FP.status(st)
    assert not skip and why == "no fingerprint recorded"                       # complete, origin unknown
    fp = FP.record(st)
    assert fp["run_id"].startswith("demo-") and fp["config"] == {"seed": 42, "lr": 0.05}
    assert FP.status(st)[0] and FP.status(st, force=True) == (False, "forced")

    (st.directory / "info.json").write_text(json.dumps({"valid": 0.9}))      # edited after the run
    skip, why = FP.status(st)
    assert not skip and "output changed since recorded: info.json" in why
    _write(st)
    FP.record(st)

    st2 = _stage(tmp_path, config={"seed": 7, "lr": 0.05})                    # configuration changed
    skip, why = FP.status(st2)
    assert not skip and why.startswith("configuration changed (seed)")

    (tmp_path / "upstream.bin").write_bytes(b"features v2")                   # upstream changed
    skip, why = FP.status(st)
    assert not skip and "upstream changed" in why and "upstream.bin" in why


def test_code_change_reruns(tmp_path, monkeypatch):
    st = _stage(tmp_path)
    _write(st)
    FP.record(st)
    real = FP.code_closure
    monkeypatch.setattr(FP, "code_closure", lambda roots: real(roots) | {"src/finguard/models/calibration.py": "edited"})
    skip, why = FP.status(st)
    assert not skip and "code changed (src/finguard/models/calibration.py)" in why


def test_code_closure_follows_imports_but_not_orchestration():
    c = FP.code_closure(["finguard.models.lgbm"])
    assert {"src/finguard/models/lgbm.py", "src/finguard/models/dataset.py", "src/finguard/features/build.py",
            "src/finguard/config.py", "src/finguard/models/__init__.py"} <= set(c)
    assert "src/finguard/phase2.py" not in c and "src/finguard/stage_outputs.py" not in c
    assert "src/finguard/phase2.py" in FP.code_closure(["finguard.phase2"])        # a root is always included


def test_directory_upstream_uses_the_recorded_fingerprint(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "X.npy").write_bytes(b"big matrix")
    writer = FP.Stage("features_demo", cache, {"X.npy": "npy"})
    np.save(cache / "X.npy", np.zeros(3))
    FP.record(writer)
    h = FP.upstream_hashes([cache])
    assert h == {f"{FP._rel(cache)}/X.npy": FP.sha256(cache / "X.npy")}
    (cache / "X.npy").unlink()                                                # deleted: still identified by the record
    assert FP.upstream_hashes([cache]) == h
    assert FP.upstream_hashes([tmp_path / "nowhere"]) == {f"{FP._rel(tmp_path / 'nowhere')}/": "missing"}


# --------------------------------------------------------------------------- baseline protection
def _protect(monkeypatch, st: FP.Stage, names=("info.json", "preds.npz")):
    man = {_rel(st, n): FP.sha256(st.directory / n) for n in names}
    monkeypatch.setattr(FP, "protected_files", lambda: dict(man))
    return man


def test_baseline_outputs_without_fingerprint_are_kept(tmp_path, monkeypatch):
    st = _stage(tmp_path)
    _write(st)
    _protect(monkeypatch, st)
    skip, why = FP.status(st)
    assert skip and "identical to the manifest" in why


def test_protected_outputs_are_never_overwritten_silently(tmp_path, monkeypatch):
    st = _stage(tmp_path)
    _write(st)
    _protect(monkeypatch, st)
    FP.record(st)
    with pytest.raises(FP.StageBlocked, match="configuration changed.*protected baseline"):
        FP.status(_stage(tmp_path, config={"seed": 1, "lr": 0.05}))
    (st.directory / "info.json").write_text(json.dumps({"valid": 0.1}))
    with pytest.raises(FP.StageBlocked, match="changed since the fingerprint"):
        FP.status(st)
    assert FP.status(st, force=True) == (False, "forced")                     # --force: deliberate overwrite


def test_missing_protected_output_blocks_unless_reproducing(tmp_path, monkeypatch):
    st = _stage(tmp_path)
    _write(st)
    _protect(monkeypatch, st)
    (st.directory / "preds.npz").unlink()
    with pytest.raises(FP.StageBlocked, match="FINGUARD_REPRODUCE"):
        FP.status(st)
    monkeypatch.setenv("FINGUARD_REPRODUCE", "1")                             # clean clone: rebuild
    skip, why = FP.status(st)
    assert not skip and why.startswith("reproduction mode")


def test_preserved_output_is_checked_but_never_blocks(tmp_path, monkeypatch):
    st = _stage(tmp_path, preserve=("preds.npz",))
    _write(st)
    _protect(monkeypatch, st, names=("preds.npz",))
    assert FP.status(st) == (False, "no fingerprint recorded")                # the stage may run: it keeps preds.npz
    np.savez_compressed(st.directory / "preds.npz", test_raw=np.ones(3))
    with pytest.raises(FP.StageBlocked, match="differs from the baseline manifest"):
        FP.status(st)


def test_adopt(tmp_path, monkeypatch):
    st = _stage(tmp_path)
    assert FP.adopt(st)[0] is False                                          # nothing to adopt
    _write(st)
    man = _protect(monkeypatch, st)
    (st.directory / "info.json").write_text(json.dumps({"valid": 0.7}))
    ok, why = FP.adopt(st)
    assert not ok and "differs from the baseline manifest" in why and not st.path.exists()
    _write(st)
    assert FP.sha256(st.directory / "info.json") == man[_rel(st, "info.json")]
    ok, why = FP.adopt(st)
    assert ok and json.loads(st.path.read_text())["adopted"] is True
    assert FP.status(st)[0]


# --------------------------------------------------------------------------- phase2 command line
def test_phase2_adopt_and_status_run_nothing(monkeypatch, tmp_path, capsys):
    st = _stage(tmp_path)
    _write(st)
    monkeypatch.setattr(phase2, "specs", lambda name: [st])
    ran = []
    monkeypatch.setattr(phase2, "STAGES", {"lgbm": lambda force: ran.append(force)})
    monkeypatch.setattr(sys, "argv", ["phase2", "--status"])
    phase2.main()
    assert "demo: RUN - no fingerprint recorded" in capsys.readouterr().out and ran == []
    monkeypatch.setattr(sys, "argv", ["phase2", "--adopt"])
    with pytest.raises(SystemExit) as e:
        phase2.main()
    assert e.value.code == 0 and ran == [] and st.path.exists()
    monkeypatch.setattr(sys, "argv", ["phase2", "--status"])
    phase2.main()
    assert "demo: skip - up to date" in capsys.readouterr().out


def test_phase2_stops_cleanly_when_blocked(monkeypatch, tmp_path):
    def blocked(force):
        raise FP.StageBlocked("lgbm_numeric: configuration changed, but ... protected")
    monkeypatch.setattr(phase2, "STAGES", {"lgbm": blocked})
    monkeypatch.setattr(phase2, "ART", tmp_path)
    monkeypatch.setattr(sys, "argv", ["phase2", "--stage", "lgbm"])
    with pytest.raises(SystemExit) as e:
        phase2.main()
    assert e.value.code == 2


def test_fit_config_records_every_training_argument():
    spec = phase2.fit_spec("retrain_seed3", "main", "numeric", True, seed=3, num_boost_round=2274, early_stopping=None)
    t = spec.config["train"]
    assert t["seed"] == 3 and t["num_boost_round"] == 2274 and t["early_stopping"] is None and t["params"] is None
    assert spec.config["base_params"]["num_threads"] == phase2.lgbm.BASE_PARAMS["num_threads"]
    assert spec.config["split_days"] == {"train": (0, 120), "valid": (121, 151), "test": (152, 181)}
    cols = phase2.fit_spec("v", "main", "numeric", columns=["a", "b"]).config["train"]["columns"]
    assert cols == {"n": 2, "sha256": FP.digest(["a", "b"])}


# --------------------------------------------------------------------------- calibration report
def test_calibration_report_matches_its_definition():
    rs = np.random.RandomState(0)
    y_va, y_te = (rs.rand(4000) < 0.05).astype(int), (rs.rand(3000) < 0.05).astype(int)
    preds = {"valid_raw": rs.randn(4000) + 3 * y_va - 3, "test_raw": rs.randn(3000) + 3 * y_te - 3}
    b = bundle.build(None, y_va, preds, "numeric", {"columns": []})
    r = bundle.evaluate(b, y_va, y_te, preds)
    p_te = b["isotonic"].predict(preds["test_raw"])
    assert r["test"]["isotonic"]["brier"] == pytest.approx(np.mean((p_te - y_te) ** 2))
    p_raw = 1 / (1 + np.exp(-preds["test_raw"]))
    assert r["test"]["uncalibrated"]["brier"] == pytest.approx(np.mean((p_raw - y_te) ** 2))
    assert r["validation"]["isotonic"]["ece"] < 0.005                        # in-sample: near zero by construction
    shares = {row["band"]: row["share_of_rows"] for row in r["validation"]["bands"]}
    assert shares["High"] == pytest.approx(0.01, abs=1e-3) and shares["Medium"] == pytest.approx(0.04, abs=1e-3)
    assert "in-sample" in r["validation"]["note"] and "evaluation only" in r["test"]["note"]


def test_apply_is_the_scorer_formula():
    rs = np.random.RandomState(1)
    y = (rs.rand(500) < 0.1).astype(int)
    raw = rs.randn(500) + 2 * y
    b = {"isotonic": calibration.fit_isotonic(raw, y), "bands": calibration.fit_bands(raw)}
    out = bundle.apply(b, raw)
    assert np.array_equal(out["band"], b["bands"].assign(raw))
    assert out["score"].min() >= 1.0 and out["score"].max() <= 99.0
    assert np.allclose(out["probability"], b["isotonic"].predict(raw))
