"""P0 (reproducibility): stage completeness and resume logic, the calibrate stage, the baseline
manifest and test-month protection, the environment lock and the DVC commit helper.
Synthetic files only; no Kaggle data, no training."""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import _synthetic
from finguard import baseline, phase2, phase2b, split
from finguard import stage_outputs as SO
from finguard.features.build import FeatureBuilder
from finguard.mlops import pipeline
from finguard.models import calibration, dataset

MODEL_TEXT = "tree\nversion=v4\nnum_class=1\n"
MODEL_BYTES = MODEL_TEXT.encode()          # written as bytes: write_text would turn \n into \r\n on Windows


# --------------------------------------------------------------------------- helpers
def write_fit(d: Path, model: bool = True, preds: bool = True, info: bool = True, columns: bool = True, n: int = 5) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    if info:
        (d / "info.json").write_text(json.dumps({"name": d.name, "valid": {"pr_auc": 0.5}, "test": {"pr_auc": 0.4}}))
    if preds:
        np.savez_compressed(d / "preds.npz", valid_idx=np.arange(n), valid_raw=np.zeros(n), test_idx=np.arange(n), test_raw=np.zeros(n))
    if model:
        (d / "model.txt").write_bytes(MODEL_BYTES)
    if columns:
        (d / "columns.json").write_text(json.dumps({"columns": ["a", "b"], "categorical": []}))
    return d


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- stage completeness
def test_complete_stage_outputs_count_as_done(tmp_path):
    d = write_fit(tmp_path / "lgbm_numeric")
    assert SO.problems(d, SO.fit_outputs(save_model=True)) == []
    assert phase2._done(d, force=False, outputs=SO.fit_outputs(save_model=True))


@pytest.mark.parametrize("missing, reason", [("model", "missing model.txt"), ("preds", "missing preds.npz"),
                                             ("info", "missing info.json"), ("columns", "missing columns.json")])
def test_a_missing_output_makes_the_stage_incomplete(tmp_path, missing, reason):
    d = write_fit(tmp_path / "s", **{missing: False})
    assert reason in SO.problems(d, SO.fit_outputs(save_model=True))
    assert not phase2._done(d, force=False, outputs=SO.fit_outputs(save_model=True))


def test_info_json_alone_is_not_done(tmp_path):
    """The state of a fresh clone: Git holds info.json, not the model or predictions."""
    d = write_fit(tmp_path / "lgbm_numeric", model=False, preds=False, columns=False)
    assert not phase2._done(d, force=False, outputs=SO.fit_outputs(save_model=True))
    assert not phase2._done(d, force=False)                              # default: a fit without a model file


@pytest.mark.parametrize("break_it, reason", [
    (lambda d: (d / "model.txt").write_text("not a model"), "not a LightGBM text model"),
    (lambda d: (d / "info.json").write_text("{broken"), "info.json unreadable"),
    (lambda d: (d / "info.json").write_text(json.dumps({"name": "x"})), "info.json lacks valid, test"),
    (lambda d: np.savez_compressed(d / "preds.npz", valid_idx=np.arange(3), valid_raw=np.zeros(3)), "preds.npz lacks test_idx"),
    (lambda d: np.savez_compressed(d / "preds.npz", valid_idx=np.arange(3), valid_raw=np.zeros(4), test_idx=np.arange(2),
                                   test_raw=np.zeros(2)), "differ in length"),
    (lambda d: (d / "preds.npz").write_bytes(b""), "empty preds.npz"),
])
def test_unreadable_outputs_make_the_stage_incomplete(tmp_path, break_it, reason):
    d = write_fit(tmp_path / "s")
    break_it(d)
    found = "; ".join(SO.problems(d, SO.fit_outputs(save_model=True)))
    assert reason in found, found


def test_force_always_recomputes(tmp_path):
    d = write_fit(tmp_path / "lgbm_numeric")
    assert not phase2._done(d, force=True, outputs=SO.fit_outputs(save_model=True))


class _Booster:
    def save_model(self, path, num_iteration=None):
        Path(path).write_bytes(MODEL_BYTES)


def _stub_training(monkeypatch, tmp_path):
    """phase2._fit_and_save with LightGBM and scoring replaced; returns the list of trained names."""
    calls = []
    monkeypatch.setattr(phase2, "ART", tmp_path)
    monkeypatch.setattr(phase2, "_track", lambda name: None)

    def train(fs, **kw):
        calls.append(kw)
        return SimpleNamespace(booster=_Booster(), columns=["a", "b"], categorical=[], params={"seed": 42}, best_iteration=7,
                               seconds=0.0, valid_curve=[])
    monkeypatch.setattr(phase2.lgbm, "train", train)
    monkeypatch.setattr(phase2, "_score_split", lambda model, fs: {"valid_idx": np.arange(4), "valid_raw": np.linspace(0, 1, 4),
                                                                    "test_idx": np.arange(4), "test_raw": np.linspace(0, 1, 4)})
    y = np.array([0, 1, 0, 1], dtype="int8")
    monkeypatch.setattr(dataset, "PROCESSED_DIR", tmp_path / "processed")
    fs = SimpleNamespace(scheme="main", y=y, masks={"valid": np.ones(4, bool), "test": np.ones(4, bool)},
                         builder=SimpleNamespace(codes_as="numeric"))
    return calls, fs


def test_fit_and_save_skips_only_complete_fingerprinted_stages_and_obeys_force(monkeypatch, tmp_path):
    """Phase A: complete outputs are not enough; the run that wrote them must have been fingerprinted."""
    calls, fs = _stub_training(monkeypatch, tmp_path)
    write_fit(tmp_path / "lgbm_numeric")                                       # complete, but no fingerprint: unknown origin
    phase2._fit_and_save("lgbm_numeric", fs, force=False, save_model=True)
    assert len(calls) == 1
    phase2._fit_and_save("lgbm_numeric", fs, force=False, save_model=True)    # fingerprinted: skipped
    assert len(calls) == 1
    (tmp_path / "lgbm_numeric" / "model.txt").unlink()                         # model file gone: retrain
    phase2._fit_and_save("lgbm_numeric", fs, force=False, save_model=True)
    assert len(calls) == 2 and (tmp_path / "lgbm_numeric" / "model.txt").exists()
    (tmp_path / "lgbm_numeric" / "preds.npz").unlink()                         # predictions gone: retrain
    phase2._fit_and_save("lgbm_numeric", fs, force=False, save_model=True)
    assert len(calls) == 3 and SO.complete(tmp_path / "lgbm_numeric", SO.fit_outputs(True))
    phase2._fit_and_save("lgbm_numeric", fs, force=True, save_model=True)    # --force: retrain although complete
    assert len(calls) == 4
    phase2._fit_and_save("lgbm_numeric", fs, force=False, save_model=True, seed=3)   # configuration changed: retrain
    assert len(calls) == 5 and calls[-1]["seed"] == 3


def test_command_line_force_reaches_every_stage(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(phase2, "STAGES", {"lgbm": lambda force: seen.setdefault("lgbm", force),
                                           "calibrate": lambda force: seen.setdefault("calibrate", force)})
    monkeypatch.setattr(phase2, "ART", tmp_path)
    monkeypatch.setattr(sys, "argv", ["phase2", "--force"])
    phase2.main()
    assert seen == {"lgbm": True, "calibrate": True}
    seen.clear()
    monkeypatch.setattr(sys, "argv", ["phase2", "--stage", "calibrate"])
    phase2.main()
    assert seen == {"calibrate": False}


def test_feature_cache_without_meta_is_rebuilt(monkeypatch, tmp_path):
    monkeypatch.setattr(dataset, "PROCESSED_DIR", tmp_path)
    d = tmp_path / "main_numeric"
    d.mkdir()
    np.save(d / "X.npy", np.zeros((2, 2), dtype="float32"))                    # X.npy alone (meta.pkl lost)
    built = []
    monkeypatch.setattr(phase2.dataset, "build", lambda scheme, codes: built.append(codes) or SimpleNamespace())
    monkeypatch.setattr(phase2, "_check_contract", lambda fs, codes: None)

    def save(fs, codes):                                                        # what dataset.save writes
        out = tmp_path / f"main_{codes}"
        out.mkdir(exist_ok=True)
        np.save(out / "X.npy", np.zeros((2, 2), dtype="float32"))
        (out / "meta.pkl").write_bytes(pickle.dumps({"columns": ["a", "b"]}))
        (out / "summary.json").write_text("{}")
    monkeypatch.setattr(phase2.dataset, "save", save)
    phase2.stage_features(force=False)
    assert built == ["numeric", "category"]
    phase2.stage_features(force=False)                                          # rebuilt and fingerprinted: skipped
    assert built == ["numeric", "category"]


def test_phase2b_resume_check(monkeypatch, tmp_path):
    from finguard import config as C
    from finguard import fingerprint as FP
    monkeypatch.setattr(phase2b, "ART", tmp_path)
    monkeypatch.setattr(dataset, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(C, "INTERIM_DIR", tmp_path / "interim")
    nov = tmp_path / "novelty"
    nov.mkdir()
    (nov / "info.json").write_text(json.dumps({"combiner": {}}))
    assert not phase2b._done(nov, force=False)                                  # predictions missing
    np.savez_compressed(nov / "preds.npz", flag_new_device=np.zeros(3), combined_test_raw=np.zeros(3))
    assert not phase2b._done(nov, force=False)                                  # complete, never fingerprinted
    FP.record(phase2b.spec("novelty"))
    assert phase2b._done(nov, force=False) and not phase2b._done(nov, force=True)
    lrv = tmp_path / "lr_variants"
    lrv.mkdir()
    (lrv / "info.json").write_text(json.dumps({"variants": []}))
    FP.record(phase2b.spec("lr_variants"))
    assert phase2b._done(lrv, force=False)                                      # writes no predictions by design
    ifo = tmp_path / "iforest"
    ifo.mkdir()
    (ifo / "info.json").write_text(json.dumps({"variants": {}}))
    np.savez_compressed(ifo / "preds.npz", curated_valid=np.zeros(2))
    assert not phase2b._done(ifo, force=False)                                  # feature_all_rows missing


# --------------------------------------------------------------------------- calibrate stage
def _calibration_world(tmp_path, monkeypatch, seed: int = 0, test_label_seed: int = 1):
    """Synthetic labelled period (days 0-181), saved predictions, selection and columns in a temp ART."""
    rs = np.random.RandomState(seed)
    day = np.repeat(np.arange(182), 6)
    m = split.masks(day)
    y = (rs.rand(len(day)) < 0.08).astype("int8")
    y[m["test"]] = (np.random.RandomState(test_label_seed).rand(int(m["test"].sum())) < 0.5)   # test labels vary by seed
    raw = rs.randn(len(day)) + 2.0 * y * (~m["test"])
    preds = {"valid_idx": np.flatnonzero(m["valid"]), "valid_raw": raw[m["valid"]],
             "test_idx": np.flatnonzero(m["test"]), "test_raw": rs.randn(int(m["test"].sum()))}
    monkeypatch.setattr(phase2, "ART", tmp_path)
    (tmp_path / "selection.json").write_text(json.dumps({"codes_as": "numeric"}))
    d = tmp_path / "lgbm_numeric"
    d.mkdir(exist_ok=True)
    np.savez_compressed(d / "preds.npz", **preds)
    columns = {"columns": ["a", "b"], "categorical": []}
    (d / "columns.json").write_text(json.dumps(columns))
    builder = FeatureBuilder(fit_days=(0, 40)).fit(_synthetic.frame(n=800, days=60))
    fs = SimpleNamespace(y=y, masks=m, builder=builder)
    monkeypatch.setattr(phase2.dataset, "load", lambda scheme, codes: fs)
    monkeypatch.setattr(dataset, "PROCESSED_DIR", tmp_path / "processed")
    return fs, preds, columns


def _notebook_bundle(fs, preds, columns):
    """What notebook 06 writes, built independently of phase2.build_bundle."""
    y_va = fs.y[fs.masks["valid"]].astype(int)
    return {"builder": pickle.loads(pickle.dumps(fs.builder)), "model_file": "artifacts/phase2/lgbm_numeric/model.txt",
            "columns": columns, "isotonic": calibration.fit_isotonic(preds["valid_raw"], y_va),
            "bands": calibration.fit_bands(preds["valid_raw"]), "codes_as": "numeric", "note": phase2.BUNDLE_NOTE}


def test_calibrate_matches_the_notebook_bundle_and_never_writes_the_serving_bundle(tmp_path, monkeypatch):
    fs, preds, columns = _calibration_world(tmp_path, monkeypatch)
    serving = tmp_path / phase2.SERVING_BUNDLE
    serving.write_bytes(pickle.dumps(_notebook_bundle(fs, preds, columns)))
    before, mtime = sha(serving), serving.stat().st_mtime_ns
    phase2.stage_calibrate(force=False)
    report = json.loads((tmp_path / phase2.CHECK_REPORT).read_text())
    assert report["match"] is True, [c for c in report["checks"] if not c["match"]]
    assert {c["check"] for c in report["checks"]} >= {"band thresholds (raw score)", "isotonic calibration (thresholds and settings)",
                                                     "feature builder (fitted on the training window)"}
    assert sha(serving) == before and serving.stat().st_mtime_ns == mtime and report["serving_bundle"]["unchanged"]
    assert SO.complete(tmp_path, SO.CALIBRATE_OUTPUTS)
    phase2.stage_calibrate(force=False)                                         # complete: skipped
    assert json.loads((tmp_path / phase2.CHECK_REPORT).read_text())["created"] == report["created"]


def test_calibration_never_reads_test_labels(tmp_path, monkeypatch):
    out = []
    for test_seed in (1, 2):                                                    # same data, different test labels
        fs, preds, columns = _calibration_world(tmp_path, monkeypatch, test_label_seed=test_seed)
        phase2.stage_calibrate(force=True)
        with open(tmp_path / phase2.CHECK_BUNDLE, "rb") as f:
            out.append(pickle.load(f))
    a, b = out
    assert np.array_equal(a["isotonic"].X_thresholds_, b["isotonic"].X_thresholds_)
    assert np.array_equal(a["isotonic"].y_thresholds_, b["isotonic"].y_thresholds_)
    assert (a["bands"].high, a["bands"].medium) == (b["bands"].high, b["bands"].medium)


def test_calibrate_reports_a_different_serving_bundle(tmp_path, monkeypatch):
    fs, preds, columns = _calibration_world(tmp_path, monkeypatch)
    other = _notebook_bundle(fs, preds, columns)
    other["bands"] = calibration.Bands(high=other["bands"].high + 0.1, medium=other["bands"].medium)
    (tmp_path / phase2.SERVING_BUNDLE).write_bytes(pickle.dumps(other))
    phase2.stage_calibrate(force=True)
    report = json.loads((tmp_path / phase2.CHECK_REPORT).read_text())
    failed = {c["check"] for c in report["checks"] if not c["match"]}
    assert report["match"] is False and "band thresholds (raw score)" in failed


def test_calibrate_writes_the_serving_bundle_on_a_clean_clone(tmp_path, monkeypatch):
    """Phase A: the pipeline, not notebook 06, produces the serving bundle when there is none."""
    fs, preds, columns = _calibration_world(tmp_path, monkeypatch)
    phase2.stage_calibrate(force=False)
    serving = tmp_path / phase2.SERVING_BUNDLE
    report = json.loads((tmp_path / phase2.CHECK_REPORT).read_text())
    assert serving.exists() and report["serving_bundle"]["written_by_this_run"] and report["match"] is True
    with open(serving, "rb") as f:
        written = pickle.load(f)
    nb = _notebook_bundle(fs, preds, columns)
    assert phase2.compare_bundles(written, nb, preds)["match"]                 # the same bundle notebook 06 wrote
    before = sha(serving)
    phase2.stage_calibrate(force=True)                                          # --force never overwrites it
    assert sha(serving) == before
    assert not json.loads((tmp_path / phase2.CHECK_REPORT).read_text())["serving_bundle"]["written_by_this_run"]


def test_build_bundle_takes_validation_labels_only():
    preds = {"valid_raw": np.zeros(5)}
    with pytest.raises(ValueError):
        phase2.build_bundle(None, np.zeros(6), preds, "numeric", {})


# --------------------------------------------------------------------------- baseline manifest
def test_test_ids_runs_and_hash():
    day = np.array([150, 152, 152, 153, 181, 182, 160])
    tid = np.array([10, 13, 11, 12, 20, 21, 15])
    t = baseline.test_ids(day, tid)
    assert t["count"] == 5 and (t["first"], t["last"]) == (11, 20) and t["runs"] == [[11, 13], [15, 15], [20, 20]]
    assert t["sha256"] == hashlib.sha256(b"11\n12\n13\n15\n20").hexdigest()
    with pytest.raises(ValueError):
        baseline.test_ids(np.array([152, 152]), np.array([5, 5]))


def _fake_repo(root: Path) -> None:
    (root / "artifacts" / "phase2" / "lgbm_numeric").mkdir(parents=True)
    (root / "reports" / "tables").mkdir(parents=True)
    (root / "artifacts" / "phase2" / "lgbm_numeric" / "model.txt").write_bytes(MODEL_BYTES)
    (root / "reports" / "tables" / "phase2_results.json").write_text("{}")
    (root / "artifacts" / "registry.json").write_text(json.dumps({"models": [{
        "model_id": "lgbm_numeric-v1", "model_file": "artifacts/phase2/lgbm_numeric/model.txt",
        "model_sha256": hashlib.sha256(MODEL_BYTES).hexdigest()}], "aliases": {"champion": "lgbm_numeric-v1"}}))


IDS = baseline.test_ids(np.array([152, 153, 160]), np.array([100, 101, 102]))


def test_manifest_create_check_and_never_overwrite(tmp_path):
    _fake_repo(tmp_path)
    out = tmp_path / "reports" / "audit" / "baseline_manifest.json"
    baseline.create(out, root=tmp_path, ids=IDS)
    man = json.loads(out.read_text())
    assert set(man["files"]) == {"artifacts/phase2/lgbm_numeric/model.txt", "artifacts/registry.json",
                                 "reports/tables/phase2_results.json"}
    assert man["test_ids"] == IDS and man["model"]["registry"][0]["file_matches_registry"] is True
    assert baseline.check(out, root=tmp_path, ids=IDS)["valid"]
    with pytest.raises(FileExistsError):
        baseline.create(out, root=tmp_path, ids=IDS)
    (tmp_path / "artifacts" / "phase2" / "model_bundle_check.json").write_text("{}")      # a new file is allowed
    r = baseline.check(out, root=tmp_path, ids=IDS)
    assert r["valid"] and r["new"] == ["artifacts/phase2/model_bundle_check.json"]
    (tmp_path / "reports" / "tables" / "phase2_results.json").write_text('{"changed": 1}')
    (tmp_path / "artifacts" / "phase2" / "lgbm_numeric" / "model.txt").unlink()
    r = baseline.check(out, root=tmp_path, ids=IDS)
    assert not r["valid"] and r["changed"] == ["reports/tables/phase2_results.json"]
    assert r["missing"] == ["artifacts/phase2/lgbm_numeric/model.txt"]
    other = baseline.test_ids(np.array([152, 153]), np.array([100, 101]))
    assert not baseline.check(out, root=tmp_path, ids=other)["test_ids_unchanged"]
    baseline.create(out, replace=True, root=tmp_path, ids=IDS)                 # the old manifest is kept
    assert len(list(out.parent.glob("baseline_manifest.superseded-*.json"))) == 1


def test_gate_check_on_test_ids(tmp_path):
    day, tid = np.array([152, 153, 160]), np.array([100, 101, 102])
    man = tmp_path / "m.json"
    man.write_text(json.dumps({"test_ids": IDS}))
    assert baseline.gate_check(day, tid, manifest=man)[0]
    ok, detail = baseline.gate_check(day, np.array([100, 101, 103]), manifest=man)
    assert not ok and "vs baseline" in detail


def test_gate_check_without_a_manifest_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(baseline.config, "ROOT", tmp_path)
    ok, detail = baseline.gate_check(np.array([152]), np.array([1]), manifest=tmp_path / "reports" / "audit" / "x.json")
    assert not ok and "baseline create" in detail


# --------------------------------------------------------------------------- environment lock
def test_lock_pins_installed_requirements_and_their_dependencies():
    found, missing = baseline.closure(["pytest", "surely-not-installed-package-xyz"])
    names = {n.lower() for n, _ in found.values()}
    assert "pytest" in names and "pluggy" in names and missing == ["surely-not-installed-package-xyz"]
    env = {"captured": "now", "python": "3.13.0", "implementation": "CPython", "platform": "test", "cpu_count": 2,
           "lightgbm_threads": 2, "locked": {"pytest": found["pytest"][1]}, "not_installed": ["x"],
           "verification": {"champion": "m-v1", "sha256": "ab" * 32, "matches_champion": True}}
    text = baseline.lock_text(env)
    assert f"pytest=={found['pytest'][1]}" in text and "identical to the registered champion" in text and "Not installed" in text


def test_environment_compare_flags_model_packages(tmp_path):
    import pytest as _pytest
    lock = tmp_path / "lock.txt"
    lock.write_text(f"# header\npytest=={_pytest.__version__}\nnumpy==0.0.1\nsome-unlisted-tool==1.0\n")
    rows, ok = baseline.compare_environment(lock, env_file=tmp_path / "none.json")
    byname = {r["package"]: r for r in rows}
    assert "pytest" not in byname and byname["numpy"]["affects_model"] and not byname["some-unlisted-tool"]["affects_model"]
    assert ok is False
    lock.write_text(f"pytest=={_pytest.__version__}\nsome-unlisted-tool==1.0\n")
    assert baseline.compare_environment(lock, env_file=tmp_path / "none.json")[1] is True    # only a non-model package differs


# --------------------------------------------------------------------------- DVC commit helper
def test_pipeline_commit_records_only_complete_stages(tmp_path):
    (tmp_path / ".dvc").mkdir()
    (tmp_path / "in.txt").write_text("x")
    (tmp_path / "out_a.txt").write_text("a")
    (tmp_path / "dvc.yaml").write_text(json.dumps({"stages": {
        "a": {"cmd": "python -m finguard.mlops", "deps": ["in.txt"], "outs": ["out_a.txt"]},
        "b": {"cmd": "python -m finguard.mlops", "deps": ["in.txt"], "outs": ["out_b.txt"]}}}))
    calls = []

    def runner(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")
    lines = []
    assert pipeline.commit(root=tmp_path, log=lines.append, runner=runner) == 0
    assert calls == [["dvc", "commit", "-f", "a"], ["dvc", "status"]]
    assert any("not recorded: b" in line for line in lines)


def test_model_identifiers_detect_a_changed_model_file(tmp_path):
    _fake_repo(tmp_path)
    ident = baseline.model_identifiers(tmp_path)
    assert ident["registry"][0]["file_matches_registry"] is True and ident["aliases"] == {"champion": "lgbm_numeric-v1"}
    (tmp_path / "artifacts" / "phase2" / "lgbm_numeric" / "model.txt").write_bytes(MODEL_BYTES + b"tree=1\n")
    assert baseline.model_identifiers(tmp_path)["registry"][0]["file_matches_registry"] is False


def test_dvc_params_from_config_py_are_not_dicts():
    """DVC reads src/finguard/config.py as Python literals and compares each tracked value with what
    dvc.lock (YAML) stored. Tuples inside a dict come back as lists, so a dict such as SPLIT_DAYS
    would always show as modified: track its windows one by one instead."""
    import yaml
    from finguard import config
    stages = yaml.safe_load((config.ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    tracked = [k for st in stages.values() for p in st.get("params") or [] if isinstance(p, dict)
               for k in p.get("src/finguard/config.py", [])]
    assert "SPLIT_DAYS.train" in tracked
    for key in tracked:
        name, *path = key.split(".")
        value = getattr(config, name)
        for part in path:
            value = value[part]
        assert not isinstance(value, dict), f"{key}: a dict parameter is always reported as modified by dvc status"
