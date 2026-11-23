"""Phase 2 pipeline: every heavy computation, resumable stage by stage.

    python -m finguard.phase2                   # all stages (skips finished ones)
    python -m finguard.phase2 --stage lgbm      # one stage
    python -m finguard.phase2 --force           # recompute

Stages and outputs (artifacts/phase2/):

  features   data/processed/{scheme}_{codes}/      cached feature matrices
  lgbm       lgbm_{codes}/                         LightGBM, codes as numbers vs categories (seed 42)
  select     selection.json                        choice made on VALIDATION PR-AUC only
  calibrate  model_bundle_check.{pkl,json}         isotonic calibration + risk bands of the selected
                                                   model (validation month only), compared with the
                                                   serving bundle model_bundle.pkl, which is never written
  lr         lr/                                   logistic-regression baseline
  retrain    retrain_seed{1..5}/                   same config, 5 other seeds (stability)
  gap        gap_{codes}/                          label-delay run: train days 0-90 only
  ablation   ablation_no_entity/                   selected config without entity_* features
  shap       shap/                                 TreeSHAP family sums for alerted test rows

The test month is only scored (predictions saved); nothing is fitted or chosen on it.

Resuming: a stage is skipped only when every file it writes exists and reads back
(``finguard.stage_outputs``). Git tracks the ``info.json`` files but not the models and
predictions, so on a fresh clone every training stage runs. ``--force`` always recomputes.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np

from finguard import config
from finguard import stage_outputs as SO
from finguard.evaluation.metrics import ranking
from finguard.explain import reasons
from finguard.features.build import ENTITY_FEATURES
from finguard.models import calibration, dataset, lgbm, linear

ART = Path(config.ROOT / "artifacts" / "phase2")
SEEDS_RETRAIN = (1, 2, 3, 4, 5)
SHAP_SAMPLE = 5000
SERVING_BUNDLE = "model_bundle.pkl"            # written by notebook 06 and served by finguard.serving; never written here
CHECK_BUNDLE = "model_bundle_check.pkl"        # the calibrate stage's bundle
CHECK_REPORT = "model_bundle_check.json"       # its comparison with the serving bundle
BUNDLE_NOTE = "proxy entity = card1 + addr1 + first-seen day; heuristic grouping, not a customer"
T0 = time.time()


def log(*a) -> None:
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def _done(d: Path, force: bool, outputs: dict | None = None, label: str | None = None) -> bool:
    """True when the stage can be skipped: not forced, and every output in ``outputs`` exists and
    reads back (default: a model fit that saves no model file). ``info.json`` alone never counts."""
    if force:
        return False
    issues = SO.problems(d, outputs if outputs is not None else SO.fit_outputs(save_model=False))
    if issues and (Path(d) / "info.json").exists():
        log(f"{label or Path(d).name}: incomplete ({'; '.join(issues)}); recomputing")
    return not issues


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
    if _done(d, force, SO.fit_outputs(save_model)):
        log(f"{name}: done already")
        return
    log(f"{name}: training")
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
        if force or not SO.complete(dataset.cache_dir("main", codes), SO.FEATURE_OUTPUTS):
            log(f"features main/{codes}")
            fs = dataset.build("main", codes)
            _check_contract(fs, codes)
            dataset.save(fs, codes)
            del fs
            gc.collect()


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


def stage_select(force: bool) -> None:
    vals = {c: load_info(f"lgbm_{c}")["valid"]["pr_auc"] for c in ("numeric", "category")}
    choice = max(vals, key=vals.get)
    (ART / "selection.json").write_text(json.dumps({
        "codes_as": choice, "valid_pr_auc": vals, "rule": "higher validation PR-AUC; test month not used"}, indent=1), encoding="utf-8")
    log(f"select: codes_as={choice} {vals}")


# --------------------------------------------------------------------------- calibrate
def build_bundle(builder, y_valid: np.ndarray, preds: dict[str, np.ndarray], codes: str, columns: dict) -> dict:
    """The serving bundle as notebook 06 builds it: isotonic calibration and High / Medium band
    thresholds, both fitted on the validation month's raw scores. ``y_valid`` holds the labels of
    the validation rows only; no test-month label is passed in."""
    if len(y_valid) != len(preds["valid_raw"]):
        raise ValueError("y_valid must hold exactly the validation rows")
    iso = calibration.fit_isotonic(preds["valid_raw"], np.asarray(y_valid).astype(int))
    bands = calibration.fit_bands(preds["valid_raw"])
    return {"builder": builder, "model_file": f"artifacts/phase2/lgbm_{codes}/model.txt", "columns": columns,
            "isotonic": iso, "bands": bands, "codes_as": codes, "note": BUNDLE_NOTE}


def _same_builder(a, b) -> tuple[bool, str]:
    """Fitted state of two FeatureBuilders: windows, vocabularies, counts, NaN blocks, patterns, deciles, columns."""
    diffs = []
    for k in ("fit_days", "codes_as", "min_level_count", "max_levels", "min_pattern_count", "fit_rows_", "columns_",
              "categorical_", "blocks_", "patterns_", "vocab_"):
        if getattr(a, k, None) != getattr(b, k, None):
            diffs.append(k)
    ea, eb = getattr(a, "amt_edges_", None), getattr(b, "amt_edges_", None)
    if ea is None or eb is None or not np.array_equal(ea, eb):
        diffs.append("amt_edges_")
    fa, fb = getattr(a, "freq_", {}) or {}, getattr(b, "freq_", {}) or {}
    if set(fa) != set(fb) or any(not fa[k].equals(fb[k]) for k in fa):
        diffs.append("freq_")
    return not diffs, "identical fitted state" if not diffs else "differs in " + ", ".join(diffs)


def compare_bundles(new: dict, old: dict | None, preds: dict[str, np.ndarray]) -> dict:
    """Check the new bundle against the serving one. Calibrated probabilities and bands are compared
    on the saved raw scores of both months; no label is read."""
    if old is None:
        return {"match": False, "checks": [], "note": f"no serving bundle ({SERVING_BUNDLE}) to compare with"}
    checks = []

    def check(what: str, ok: bool, detail: str) -> None:
        checks.append({"check": what, "match": bool(ok), "detail": detail})

    check("selected code encoding", new["codes_as"] == old.get("codes_as"), f"{new['codes_as']} vs {old.get('codes_as')}")
    check("model file", new["model_file"] == old.get("model_file"), f"{new['model_file']} vs {old.get('model_file')}")
    check("model input columns", new["columns"] == old.get("columns"), f"{len(new['columns'].get('columns', []))} inputs")
    nb, ob = new["bands"], old["bands"]
    same_bands = (nb.high, nb.medium, nb.high_share, nb.medium_share) == (ob.high, ob.medium, ob.high_share, ob.medium_share)
    check("band thresholds (raw score)", same_bands,
          f"High >= {nb.high!r} vs {ob.high!r}; Medium >= {nb.medium!r} vs {ob.medium!r}")
    ni, oi = new["isotonic"], old["isotonic"]
    same_iso = (np.array_equal(ni.X_thresholds_, oi.X_thresholds_) and np.array_equal(ni.y_thresholds_, oi.y_thresholds_)
                and (ni.X_min_, ni.X_max_, ni.increasing_, ni.out_of_bounds, ni.y_min, ni.y_max)
                == (oi.X_min_, oi.X_max_, oi.increasing_, oi.out_of_bounds, oi.y_min, oi.y_max))
    check("isotonic calibration (thresholds and settings)", same_iso, f"{len(ni.X_thresholds_)} vs {len(oi.X_thresholds_)} thresholds")
    for part, month in (("valid", "validation"), ("test", "test")):
        raw = preds[f"{part}_raw"]
        d = float(np.max(np.abs(ni.predict(raw) - oi.predict(raw)))) if len(raw) else 0.0
        check(f"calibrated probability on the {month} month's raw scores", d == 0.0, f"max |difference| = {d:.3g} over {len(raw):,} rows")
        same = np.array_equal(nb.assign(raw), ob.assign(raw))
        check(f"band of every {month}-month transaction", same, f"{len(raw):,} rows")
    ok, detail = _same_builder(new["builder"], old["builder"])
    check("feature builder (fitted on the training window)", ok, detail)
    return {"match": all(c["match"] for c in checks), "checks": checks}


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stage_calibrate(force: bool) -> None:
    """Calibration and bands as a pipeline stage. Writes model_bundle_check.pkl and the comparison
    model_bundle_check.json; the serving bundle model_bundle.pkl is only read."""
    if _done(ART, force, SO.CALIBRATE_OUTPUTS, label="calibrate"):
        log("calibrate: done already")
        return
    codes = selected_codes()
    preds = load_preds(f"lgbm_{codes}")
    fs = dataset.load("main", codes)
    m = fs.masks
    if not (np.array_equal(preds["valid_idx"], np.flatnonzero(m["valid"])) and np.array_equal(preds["test_idx"], np.flatnonzero(m["test"]))):
        raise AssertionError(f"saved lgbm_{codes} predictions do not line up with the validation and test months")
    columns = json.loads((ART / f"lgbm_{codes}" / "columns.json").read_text(encoding="utf-8"))
    serving = ART / SERVING_BUNDLE
    before = _sha256(serving) if serving.exists() else None
    new = build_bundle(fs.builder, fs.y[preds["valid_idx"]], preds, codes, columns)   # validation labels only
    with open(ART / CHECK_BUNDLE, "wb") as f:
        pickle.dump(new, f, protocol=pickle.HIGHEST_PROTOCOL)
    old = None
    if serving.exists():
        with open(serving, "rb") as f:
            old = pickle.load(f)
    report = compare_bundles(new, old, preds)
    after = _sha256(serving) if serving.exists() else None
    if before != after:
        raise AssertionError(f"{SERVING_BUNDLE} changed while the calibrate stage ran")
    report |= {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "model": f"lgbm_{codes}",
               "labels_used": f"validation month only (days {config.SPLIT_DAYS['valid'][0]}-{config.SPLIT_DAYS['valid'][1]}, "
                              f"{len(preds['valid_idx']):,} rows); test-month labels are not read",
               "check_bundle": {"path": f"artifacts/phase2/{CHECK_BUNDLE}", "sha256": _sha256(ART / CHECK_BUNDLE)},
               "serving_bundle": {"path": f"artifacts/phase2/{SERVING_BUNDLE}", "sha256": before, "unchanged": before == after}}
    (ART / CHECK_REPORT).write_text(json.dumps(report, indent=1), encoding="utf-8")
    if old is None:
        log(f"calibrate: wrote {CHECK_BUNDLE}; no serving bundle to compare with")
    else:
        bad = [c["check"] for c in report["checks"] if not c["match"]]
        log(f"calibrate: wrote {CHECK_BUNDLE}; " + ("matches the serving bundle on every check" if not bad
                                                     else f"DIFFERS from the serving bundle: {', '.join(bad)}"))


def stage_lr(force: bool) -> None:
    d = ART / "lr"
    if _done(d, force, SO.LR_OUTPUTS):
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
    log(f"lr: C={model.C} valid PR-AUC={info['valid']['pr_auc']:.4f} ({model.seconds:.0f}s)")


def stage_retrain(force: bool) -> None:
    codes = selected_codes()
    main = load_info(f"lgbm_{codes}")
    fs = dataset.load("main", codes)
    for s in SEEDS_RETRAIN:
        _fit_and_save(f"retrain_seed{s}", fs, force, save_model=True, seed=s, num_boost_round=main["best_iteration"],
                      early_stopping=None)
        gc.collect()


def stage_gap(force: bool) -> None:
    codes = selected_codes()
    name = f"gap_{codes}"
    if _done(ART / name, force, SO.fit_outputs(save_model=False)):
        log(f"{name}: done already")
        return
    fs = dataset.ensure("label_delay_30d", codes)
    _fit_and_save(name, fs, force)


def stage_ablation(force: bool) -> None:
    codes = selected_codes()
    fs = dataset.load("main", codes)
    cols = [c for c in fs.builder.tree_columns if c not in ENTITY_FEATURES]
    _fit_and_save("ablation_no_entity", fs, force, columns=cols)


def stage_shap(force: bool) -> None:
    d = ART / "shap"
    if _done(d, force, SO.SHAP_OUTPUTS, label="shap"):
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
    log("shap: done")


STAGES = {"features": stage_features, "lgbm": stage_lgbm, "select": stage_select, "calibrate": stage_calibrate,
          "lr": stage_lr, "retrain": stage_retrain, "gap": stage_gap, "ablation": stage_ablation, "shap": stage_shap}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["all", *STAGES])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ART.mkdir(parents=True, exist_ok=True)
    for name, fn in STAGES.items():
        if a.stage in ("all", name):
            fn(a.force)
    log("phase 2 pipeline finished")


if __name__ == "__main__":
    main()
