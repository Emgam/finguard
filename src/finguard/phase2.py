"""Phase 2 pipeline: every heavy computation, resumable stage by stage.

    python -m finguard.phase2                   # all stages (skips finished ones)
    python -m finguard.phase2 --stage lgbm      # one stage
    python -m finguard.phase2 --force           # recompute

Stages and outputs (artifacts/phase2/):

  features   data/processed/{scheme}_{codes}/      cached feature matrices
  lgbm       lgbm_{codes}/                         LightGBM, codes as numbers vs categories (seed 42)
  select     selection.json                        choice made on VALIDATION PR-AUC only
  calibrate  model_bundle.pkl (serving bundle),     isotonic calibration + risk bands of the selected model,
             model_bundle_check.{pkl,json}         fitted on the validation month only; Brier, ECE and band
                                                   tables (test month: evaluation only). Writes the serving
                                                   bundle when there is none (clean clone) and never
                                                   overwrites an existing one: it is compared instead
  lr         lr/                                   logistic-regression baseline
  retrain    retrain_seed{1..5}/                   same config, 5 other seeds (stability)
  gap        gap_{codes}/                          label-delay run: train days 0-90 only
  ablation   ablation_no_entity/                   selected config without entity_* features
  shap       shap/                                 TreeSHAP family sums for alerted test rows

The test month is only scored (predictions saved); nothing is fitted or chosen on it.

Resuming (``finguard.fingerprint``): a stage is skipped only when every file it writes exists and
reads back, has the SHA-256 recorded when it was written, and its configuration, upstream inputs
and code are unchanged. A stage whose rerun would overwrite a protected baseline file stops and
says why. ``--force`` always recomputes; ``--adopt`` records fingerprints for existing outputs.
Each run gets a run ID, saved with its configuration in ``artifacts/fingerprints/<stage>.json``.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import pickle
import time
from pathlib import Path

import numpy as np

from finguard import config, split
from finguard import fingerprint as FP
from finguard import stage_outputs as SO
from finguard.evaluation.metrics import ranking
from finguard.explain import reasons
from finguard.features.build import ENTITY_FEATURES
from finguard.models import bundle, calibration, dataset, lgbm, linear

ART = Path(config.ROOT / "artifacts" / "phase2")
SEEDS_RETRAIN = (1, 2, 3, 4, 5)
SHAP_SAMPLE = 5000
SERVING_BUNDLE = "model_bundle.pkl"            # served by finguard.serving; written by the calibrate stage when absent, never overwritten
CHECK_BUNDLE = "model_bundle_check.pkl"        # the calibrate stage's bundle, every run
CHECK_REPORT = "model_bundle_check.json"       # its comparison with the serving bundle + the calibration report
BUNDLE_NOTE = bundle.NOTE
FIT_CODE = ["finguard.models.lgbm", "finguard.models.dataset", "finguard.evaluation.metrics"]
T0 = time.time()


def log(*a) -> None:
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def _done(d, force: bool, outputs: dict | None = None, label: str | None = None) -> bool:
    """True when the stage can be skipped.

    ``d`` is a ``fingerprint.Stage`` (the full check: outputs, integrity, configuration, upstream,
    code, baseline protection) or, for callers without a fingerprint, a directory whose
    ``outputs`` must all exist and read back. ``info.json`` alone never counts."""
    if isinstance(d, FP.Stage):
        skip, why = FP.status(d, force)
        if not skip and why != "forced":
            log(f"{d.name}: {why}; running")
        elif skip and "no fingerprint" in why:
            log(f"{d.name}: {why}")
        return skip
    if force:
        return False
    issues = SO.problems(d, outputs if outputs is not None else SO.fit_outputs(save_model=False))
    if issues and (Path(d) / "info.json").exists():
        log(f"{label or Path(d).name}: incomplete ({'; '.join(issues)}); recomputing")
    return not issues


def _record(spec: FP.Stage, run_id: str | None = None, **extra) -> str:
    fp = FP.record(spec, run_id=run_id, extra=extra or None)
    return fp["run_id"]


# --------------------------------------------------------------------------- stage specifications
def features_spec(scheme: str, codes: str) -> FP.Stage:
    return FP.Stage(f"features_{scheme}_{codes}", dataset.cache_dir(scheme, codes), SO.FEATURE_OUTPUTS,
                    config={"scheme": scheme, "codes_as": codes, "split_days": split.SCHEMES[scheme]},
                    upstream=[config.INTERIM_DIR / "train.parquet"], code=["finguard.models.dataset"])


def _train_config(kw: dict) -> dict:
    """lgbm.train's arguments with their defaults filled in (column lists by count and hash)."""
    sig = inspect.signature(lgbm.train)
    cfg = {k: v.default for k, v in sig.parameters.items()
           if k not in ("fs", "log_every", "train_mask") and v.default is not inspect.Parameter.empty}
    cfg |= {k: v for k, v in kw.items() if k not in ("log_every",)}
    if cfg.get("columns") is not None:
        cols = list(cfg["columns"])
        cfg["columns"] = {"n": len(cols), "sha256": FP.digest(cols)}
    return cfg


def fit_spec(name: str, scheme: str, codes: str, save_model: bool = False, **kw) -> FP.Stage:
    return FP.Stage(name, ART / name, SO.fit_outputs(save_model),
                    config={"kind": "lightgbm", "scheme": scheme, "codes_as": codes, "split_days": split.SCHEMES[scheme],
                            "base_params": lgbm.BASE_PARAMS, "train": _train_config(kw), "save_model": save_model},
                    upstream=[dataset.cache_dir(scheme, codes)], code=FIT_CODE)


def _write(d: Path, info: dict, preds: dict | None = None) -> None:
    d.mkdir(parents=True, exist_ok=True)
    if preds is not None:
        np.savez_compressed(d / "preds.npz", **preds)
    (d / "info.json").write_text(json.dumps(info, indent=1, default=float), encoding="utf-8")


def load_preds(name: str) -> dict[str, np.ndarray]:
    with np.load(ART / name / "preds.npz") as z:
        return {k: z[k] for k in z.files}


def load_info(name: str) -> dict:
    return json.loads((ART / name / "info.json").read_text(encoding="utf-8"))


def selected_codes() -> str:
    return json.loads((ART / "selection.json").read_text(encoding="utf-8"))["codes_as"]


def _score_split(model: lgbm.TrainedModel, fs: dataset.FeatureSet) -> dict[str, np.ndarray]:
    m = fs.masks
    out = {}
    for part in ("valid", "test"):
        idx = np.flatnonzero(m[part])
        out[f"{part}_idx"], out[f"{part}_raw"] = idx, lgbm.predict_raw(model, fs, m[part])
    return out


def _fit_and_save(name: str, fs: dataset.FeatureSet, force: bool, save_model: bool = False, **kw) -> None:
    d = ART / name
    spec = fit_spec(name, fs.scheme, fs.builder.codes_as, save_model, **kw)
    if _done(spec, force):
        log(f"{name}: done already")
        return
    run_id = FP.new_run_id(name)
    log(f"{name}: training (run {run_id})")
    model = lgbm.train(fs, log_every=0, **kw)
    preds = _score_split(model, fs)
    va, te = fs.masks["valid"], fs.masks["test"]
    info = {"name": name, "scheme": fs.scheme, "best_iteration": model.best_iteration, "seconds": model.seconds,
            "n_features": len(model.columns), "n_categorical": len(model.categorical), "params": model.params,
            "valid": ranking(fs.y[va], preds["valid_raw"]), "test": ranking(fs.y[te], preds["test_raw"]),
            "valid_curve": model.valid_curve}
    if save_model:
        d.mkdir(parents=True, exist_ok=True)
        model.booster.save_model(str(d / "model.txt"), num_iteration=model.best_iteration)
        with open(d / "columns.json", "w", encoding="utf-8") as f:
            json.dump({"columns": model.columns, "categorical": model.categorical}, f)
    _write(d, info, preds)
    _record(spec, run_id)
    log(f"{name}: best_iter={model.best_iteration} valid PR-AUC={info['valid']['pr_auc']:.4f} ({model.seconds:.0f}s)")
    _track(name)


def _track(name: str) -> None:
    """Record the run in MLflow when it is installed (finguard.mlops.tracking; never fails the stage)."""
    from finguard.mlops import tracking
    res = tracking.log_phase2_model(name)
    if res.get("run_id"):
        log(f"{name}: MLflow run {res['run_id'][:8]} ({res['status']})")


# --------------------------------------------------------------------------- stages
def stage_features(force: bool) -> None:
    for codes in ("numeric", "category"):
        spec = features_spec("main", codes)
        if not _done(spec, force):
            log(f"features main/{codes}")
            fs = dataset.build("main", codes)
            _check_contract(fs, codes)
            dataset.save(fs, codes)
            _record(spec)
            del fs
            gc.collect()
        else:
            log(f"features main/{codes}: done already")


def _check_contract(fs: dataset.FeatureSet, codes: str) -> None:
    """Feature-matrix contract (Pandera) before the matrix is cached and used for training."""
    from finguard.mlops import contracts
    if not contracts.available():
        log(f"features main/{codes}: contract not checked (pandera not installed)")
        return
    res = contracts.check_features(fs, raise_on_fail=True)
    log(f"features main/{codes}: contract passed on {res['rows']:,} sampled rows, {len(res['warnings'])} warning(s)")


def stage_lgbm(force: bool) -> None:
    for codes in ("numeric", "category"):
        fs = dataset.load("main", codes)
        _fit_and_save(f"lgbm_{codes}", fs, force, save_model=True)
        del fs
        gc.collect()


def select_spec() -> FP.Stage:
    return FP.Stage("select", ART, {"selection.json": ("json", ("codes_as",))},
                    config={"rule": "higher validation PR-AUC; test month not used", "candidates": ["numeric", "category"]},
                    upstream=[ART / "lgbm_numeric" / "info.json", ART / "lgbm_category" / "info.json"])


def stage_select(force: bool) -> None:
    spec = select_spec()
    if _done(spec, force):
        log("select: done already")
        return
    vals = {c: load_info(f"lgbm_{c}")["valid"]["pr_auc"] for c in ("numeric", "category")}
    choice = max(vals, key=vals.get)
    (ART / "selection.json").write_text(json.dumps({
        "codes_as": choice, "valid_pr_auc": vals, "rule": "higher validation PR-AUC; test month not used"}, indent=1), encoding="utf-8")
    _record(spec)
    log(f"select: codes_as={choice} {vals}")


# --------------------------------------------------------------------------- calibrate
build_bundle = bundle.build                   # kept for callers of P0: the code lives in finguard.models.bundle
compare_bundles = bundle.compare
_same_builder = bundle.same_builder


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calibrate_spec() -> FP.Stage:
    codes = selected_codes()
    return FP.Stage("calibrate", ART, SO.CALIBRATE_OUTPUTS,
                    config={"codes_as": codes, "split_days": split.SCHEMES["main"], "fitted_on": "valid",
                            "isotonic": {"out_of_bounds": "clip", "y_min": 0.0, "y_max": 1.0},
                            "bands": {"high_share": 0.01, "medium_share": 0.04}, "ece_bins": bundle.ECE_BINS},
                    upstream=[ART / "selection.json", ART / f"lgbm_{codes}" / "preds.npz", ART / f"lgbm_{codes}" / "columns.json",
                              dataset.cache_dir("main", codes)],
                    code=["finguard.models.bundle", "finguard.models.calibration", "finguard.models.dataset"],
                    preserve=(SERVING_BUNDLE,))


def stage_calibrate(force: bool) -> None:
    """Calibration and bands as a pipeline stage, fitted on the validation month only.

    Writes model_bundle_check.pkl every run, and the serving bundle model_bundle.pkl when there is
    none (a clean clone). An existing serving bundle is never overwritten, even with --force: the new
    bundle is compared with it instead. The report adds Brier score, ECE and band tables; the test
    month's labels are read after the bundle is built, for that evaluation only."""
    spec = calibrate_spec()
    if _done(spec, force):
        log("calibrate: done already")
        return
    run_id = FP.new_run_id("calibrate")
    codes = selected_codes()
    preds = load_preds(f"lgbm_{codes}")
    fs = dataset.load("main", codes)
    m = fs.masks
    if not (np.array_equal(preds["valid_idx"], np.flatnonzero(m["valid"])) and np.array_equal(preds["test_idx"], np.flatnonzero(m["test"]))):
        raise AssertionError(f"saved lgbm_{codes} predictions do not line up with the validation and test months")
    columns = json.loads((ART / f"lgbm_{codes}" / "columns.json").read_text(encoding="utf-8"))
    serving = ART / SERVING_BUNDLE
    before = _sha256(serving) if serving.exists() else None
    new = bundle.build(fs.builder, fs.y[preds["valid_idx"]], preds, codes, columns)   # validation labels only
    with open(ART / CHECK_BUNDLE, "wb") as f:
        pickle.dump(new, f, protocol=pickle.HIGHEST_PROTOCOL)
    written = before is None
    if written:                                              # clean clone: the pipeline writes the serving bundle
        tmp = serving.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(new, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(serving)
    with open(serving, "rb") as f:
        old = pickle.load(f)
    report = bundle.compare(new, old, preds)
    after = _sha256(serving)
    if not written and before != after:
        raise AssertionError(f"{SERVING_BUNDLE} changed while the calibrate stage ran")
    report["calibration"] = bundle.evaluate(new, fs.y[preds["valid_idx"]], fs.y[preds["test_idx"]], preds)
    report |= {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "run_id": run_id, "model": f"lgbm_{codes}",
               "labels_used": (f"calibration and bands fitted on the validation month only (days {config.SPLIT_DAYS['valid'][0]}-"
                               f"{config.SPLIT_DAYS['valid'][1]}, {len(preds['valid_idx']):,} rows); test-month labels read "
                               f"afterwards for the evaluation in 'calibration.test' only"),
               "check_bundle": {"path": f"artifacts/phase2/{CHECK_BUNDLE}", "sha256": _sha256(ART / CHECK_BUNDLE)},
               "serving_bundle": {"path": f"artifacts/phase2/{SERVING_BUNDLE}", "sha256": after,
                                  "written_by_this_run": written, "unchanged": written or before == after}}
    (ART / CHECK_REPORT).write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    _record(spec, run_id)
    t = report["calibration"]["test"]
    cal = (f"test Brier {t['uncalibrated']['brier']:.4f} -> {t['isotonic']['brier']:.4f}, "
           f"ECE {t['uncalibrated']['ece']:.4f} -> {t['isotonic']['ece']:.4f}")
    if written:
        log(f"calibrate: wrote the serving bundle {SERVING_BUNDLE} and {CHECK_BUNDLE}; {cal}")
    else:
        bad = [c["check"] for c in report["checks"] if not c["match"]]
        log(f"calibrate: wrote {CHECK_BUNDLE}; " + ("matches the serving bundle on every check" if not bad
                                                     else f"DIFFERS from the serving bundle: {', '.join(bad)}") + f"; {cal}")


def lr_spec() -> FP.Stage:
    return FP.Stage("lr", ART / "lr", SO.LR_OUTPUTS,
                    config={"kind": "logistic_regression", "scheme": "main", "codes_as": "numeric",
                            "split_days": split.SCHEMES["main"], "seed": config.RANDOM_SEED},
                    upstream=[dataset.cache_dir("main", "numeric")],
                    code=["finguard.models.linear", "finguard.models.dataset", "finguard.evaluation.metrics"])


def stage_lr(force: bool) -> None:
    d = ART / "lr"
    spec = lr_spec()
    if _done(spec, force):
        log("lr: done already")
        return
    fs = dataset.load("main", "numeric")
    m = fs.masks
    cols = fs.builder.columns_
    log("lr: building frames")
    import pandas as pd
    tr = pd.DataFrame(np.asarray(fs.X[m["train"]]), columns=cols)
    va = pd.DataFrame(np.asarray(fs.X[m["valid"]]), columns=cols)
    model = linear.train(tr, fs.y[m["train"]], va, fs.y[m["valid"]], fs.builder)
    del tr
    gc.collect()
    te = pd.DataFrame(np.asarray(fs.X[m["test"]]), columns=cols)
    preds = {"valid_idx": np.flatnonzero(m["valid"]), "valid_raw": model.raw(va),
             "test_idx": np.flatnonzero(m["test"]), "test_raw": model.raw(te)}
    coef = pd.DataFrame({"feature": model.prep.feature_names_, "coef": model.clf.coef_[0]})
    d.mkdir(parents=True, exist_ok=True)
    coef.to_csv(d / "coefficients.csv", index=False)
    info = {"name": "lr", "C": model.C, "grid": model.grid, "seconds": model.seconds,
            "n_inputs": len(model.prep.feature_names_), "n_numeric": len(model.prep.numeric_),
            "n_dropped_redundant": len(model.prep.dropped_redundant_), "n_log": len(model.prep.log_),
            "n_indicators": len(model.prep.indicators_), "n_onehot_groups": len(model.prep.onehot_),
            "valid": ranking(fs.y[m["valid"]], preds["valid_raw"]), "test": ranking(fs.y[m["test"]], preds["test_raw"])}
    _write(d, info, preds)
    _record(spec)
    log(f"lr: C={model.C} valid PR-AUC={info['valid']['pr_auc']:.4f} ({model.seconds:.0f}s)")


def retrain_specs() -> list[FP.Stage]:
    codes = selected_codes()
    best = load_info(f"lgbm_{codes}")["best_iteration"]
    return [fit_spec(f"retrain_seed{s}", "main", codes, True, seed=s, num_boost_round=best, early_stopping=None)
            for s in SEEDS_RETRAIN]


def stage_retrain(force: bool) -> None:
    codes = selected_codes()
    main = load_info(f"lgbm_{codes}")
    fs = dataset.load("main", codes)
    for s in SEEDS_RETRAIN:
        _fit_and_save(f"retrain_seed{s}", fs, force, save_model=True, seed=s, num_boost_round=main["best_iteration"],
                      early_stopping=None)
        gc.collect()


def gap_specs() -> list[FP.Stage]:
    codes = selected_codes()
    return [features_spec("label_delay_30d", codes), fit_spec(f"gap_{codes}", "label_delay_30d", codes)]


def stage_gap(force: bool) -> None:
    codes = selected_codes()
    feat, spec = gap_specs()
    if _done(spec, force):                                   # checked first: no feature cache is built for a finished run
        log(f"{spec.name}: done already")
        return
    if not _done(feat, force):
        log(f"features label_delay_30d/{codes}")
        dataset.save(dataset.build("label_delay_30d", codes), codes)
        _record(feat)
    fs = dataset.load("label_delay_30d", codes)
    _fit_and_save(spec.name, fs, force)


def _ablation_columns(fs: dataset.FeatureSet) -> list[str]:
    return [c for c in fs.builder.tree_columns if c not in ENTITY_FEATURES]


def ablation_spec() -> FP.Stage:
    codes = selected_codes()
    return fit_spec("ablation_no_entity", "main", codes, columns=_ablation_columns(dataset.load("main", codes)))


def stage_ablation(force: bool) -> None:
    codes = selected_codes()
    fs = dataset.load("main", codes)
    _fit_and_save("ablation_no_entity", fs, force, columns=_ablation_columns(fs))


def shap_spec() -> FP.Stage:
    codes = selected_codes()
    up = [ART / f"lgbm_{codes}" / f for f in ("model.txt", "preds.npz", "columns.json")]
    up += [ART / f"retrain_seed{s}" / "model.txt" for s in SEEDS_RETRAIN] + [dataset.cache_dir("main", codes)]
    return FP.Stage("shap", ART / "shap", SO.SHAP_OUTPUTS,
                    config={"sample": SHAP_SAMPLE, "seed": config.RANDOM_SEED, "retrain_seeds": SEEDS_RETRAIN,
                            "bands": {"high_share": 0.01, "medium_share": 0.04}},
                    upstream=up, code=["finguard.explain.reasons", "finguard.models.calibration", "finguard.models.dataset"])


def stage_shap(force: bool) -> None:
    d = ART / "shap"
    spec = shap_spec()
    if _done(spec, force):
        log("shap: done already")
        return
    import lightgbm as lgb
    codes = selected_codes()
    fs = dataset.load("main", codes)
    main = load_preds(f"lgbm_{codes}")
    bands = calibration.fit_bands(main["valid_raw"])
    test_idx, test_raw = main["test_idx"], main["test_raw"]
    alert = test_idx[bands.assign(test_raw) != "Low"]
    rs = np.random.RandomState(config.RANDOM_SEED)
    sample = np.sort(rs.choice(test_idx, SHAP_SAMPLE, replace=False))
    cols = json.loads((ART / f"lgbm_{codes}" / "columns.json").read_text(encoding="utf-8"))["columns"]
    booster = lgb.Booster(model_file=str(ART / f"lgbm_{codes}" / "model.txt"))
    X_alert = np.asarray(fs.X[alert][:, fs.cols(cols)])
    X_sample = np.asarray(fs.X[sample][:, fs.cols(cols)])
    out = {"columns": cols, "alert_idx": alert, "sample_idx": sample, "bands": bands}
    log(f"shap: main model on {len(alert)} alerted + {len(sample)} sampled test rows")
    c_alert = booster.predict(X_alert, pred_contrib=True)
    out["local_accuracy_max_abs_error"] = float(np.abs(c_alert.sum(1) - booster.predict(X_alert, raw_score=True)).max())
    out["main_alert"] = reasons.family_matrix(c_alert, cols)
    c_sample = booster.predict(X_sample, pred_contrib=True)
    out["main_sample"] = reasons.family_matrix(c_sample, cols)
    out["main_sample_abs_by_feature"] = np.abs(c_sample[:, :-1]).mean(axis=0)
    out["expected_value"] = float(c_alert[0, -1])
    del c_alert, c_sample
    for s in SEEDS_RETRAIN:                       # same transactions, models retrained with other seeds
        log(f"shap: retrain seed {s}")
        b = lgb.Booster(model_file=str(ART / f"retrain_seed{s}" / "model.txt"))
        out[f"seed{s}_alert"] = reasons.family_matrix(b.predict(X_alert, pred_contrib=True), cols)
        del b
        gc.collect()
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "families.pkl", "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    _record(spec)
    log("shap: done")


STAGES = {"features": stage_features, "lgbm": stage_lgbm, "select": stage_select, "calibrate": stage_calibrate,
          "lr": stage_lr, "retrain": stage_retrain, "gap": stage_gap, "ablation": stage_ablation, "shap": stage_shap}


def specs(stage: str) -> list[FP.Stage]:
    """Fingerprint specifications of a stage, without running it (``--adopt``, ``--status``)."""
    if stage == "features":
        return [features_spec("main", c) for c in ("numeric", "category")]
    if stage == "lgbm":
        return [fit_spec(f"lgbm_{c}", "main", c, True) for c in ("numeric", "category")]
    return {"select": lambda: [select_spec()], "calibrate": lambda: [calibrate_spec()], "lr": lambda: [lr_spec()],
            "retrain": retrain_specs, "gap": gap_specs, "ablation": lambda: [ablation_spec()],
            "shap": lambda: [shap_spec()]}[stage]()


def adopt_all(stages: list[str], report: callable = print) -> bool:
    """Record fingerprints for existing outputs (no rerun). False when any could not be adopted."""
    ok = True
    for st in stages:
        try:
            todo = specs(st)
        except (OSError, KeyError, ValueError) as exc:
            report(f"{st}: not adopted ({exc.__class__.__name__}: {exc})")
            ok = False
            continue
        for spec in todo:
            done, why = FP.adopt(spec)
            ok &= done
            report(f"{spec.name}: {why}")
    return ok


def status_all(stages: list[str], report: callable = print) -> None:
    for st in stages:
        try:
            todo = specs(st)
        except (OSError, KeyError, ValueError) as exc:
            report(f"{st}: cannot check ({exc.__class__.__name__}: {exc})")
            continue
        for spec in todo:
            try:
                skip, why = FP.status(spec)
                report(f"{spec.name}: {'skip' if skip else 'RUN'} - {why}")
            except FP.StageBlocked as exc:
                report(f"{spec.name}: BLOCKED - {exc}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["all", *STAGES])
    ap.add_argument("--force", action="store_true", help="recompute even when up to date (overwrites protected files)")
    ap.add_argument("--adopt", action="store_true", help="record fingerprints for existing outputs; runs nothing")
    ap.add_argument("--status", action="store_true", help="say what each stage would do; runs nothing")
    a = ap.parse_args()
    names = list(STAGES) if a.stage == "all" else [a.stage]
    if a.adopt or a.status:
        if a.adopt:
            raise SystemExit(0 if adopt_all(names) else 1)
        status_all(names)
        return
    ART.mkdir(parents=True, exist_ok=True)
    try:
        for name in names:
            STAGES[name](a.force)
    except FP.StageBlocked as exc:
        log(f"STOPPED: {exc}")
        raise SystemExit(2)
    log("phase 2 pipeline finished")


if __name__ == "__main__":
    main()
