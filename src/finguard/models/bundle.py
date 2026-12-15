"""The serving bundle: feature builder, model file, isotonic calibrator and frozen risk bands.

Built by the pipeline (``python -m finguard.phase2 --stage calibrate``), not by a notebook:

* ``build``     fits the isotonic calibrator and the High / Medium band thresholds on the
                validation month's raw scores and labels; no test-month label is passed in;
* ``apply``     the inference-time step every scorer uses: raw score -> calibrated probability,
                displayed score and band (``finguard.serving.Scorer`` calls it);
* ``evaluate``  Brier score, ECE and band tables, uncalibrated vs isotonic. On the validation
                month these are in-sample (the calibrator was fitted there); on the test month
                they are an evaluation only, computed after the bundle is built;
* ``compare``   checks a new bundle against an existing one (thresholds, calibrated values and
                bands on saved raw scores, fitted feature builder); no label is read.
"""
from __future__ import annotations

import numpy as np

from finguard.evaluation import metrics as M
from finguard.models import calibration

NOTE = "proxy entity = card1 + addr1 + first-seen day; heuristic grouping, not a customer"
ECE_BINS = 10                       # equal-count bins, as notebook 06 and phase2_results.json


def build(builder, y_valid: np.ndarray, preds: dict[str, np.ndarray], codes: str, columns: dict) -> dict:
    """Isotonic calibration and band thresholds fitted on the validation month only.

    ``y_valid`` holds the labels of the validation rows only; the dict layout is the one notebook 06
    wrote and ``finguard.serving`` reads."""
    if len(y_valid) != len(preds["valid_raw"]):
        raise ValueError("y_valid must hold exactly the validation rows")
    iso = calibration.fit_isotonic(preds["valid_raw"], np.asarray(y_valid).astype(int))
    bands = calibration.fit_bands(preds["valid_raw"])
    return {"builder": builder, "model_file": f"artifacts/phase2/lgbm_{codes}/model.txt", "columns": columns,
            "isotonic": iso, "bands": bands, "codes_as": codes, "note": NOTE}


def sigmoid(raw: np.ndarray) -> np.ndarray:
    """LightGBM's own (uncalibrated) probability for a binary model's raw score."""
    return 1.0 / (1.0 + np.exp(-np.asarray(raw, dtype="float64")))


def apply(bundle: dict, raw: np.ndarray) -> dict[str, np.ndarray]:
    """Calibrated probability, 1-99 score and band for raw scores (vectorised).

    Isotonic plateaus reach exactly 0 and 1; certainty is never shown, so the score is capped at 1-99."""
    raw = np.asarray(raw, dtype="float64")
    p = bundle["isotonic"].predict(raw)
    return {"raw_score": raw, "probability": p, "score": np.round(100 * np.clip(p, 0.01, 0.99), 1),
            "band": bundle["bands"].assign(raw)}


def _month(y: np.ndarray, raw: np.ndarray, bundle: dict) -> dict:
    out = apply(bundle, raw)
    y = np.asarray(y).astype(int)
    return {"rows": int(len(y)), "frauds": int(y.sum()),
            "uncalibrated": M.calibration(y, sigmoid(raw), ECE_BINS),
            "isotonic": M.calibration(y, out["probability"], ECE_BINS),
            "bands": calibration.band_table(y, raw, bundle["bands"], out["probability"]).to_dict("records")}


def evaluate(bundle: dict, y_valid: np.ndarray, y_test: np.ndarray, preds: dict[str, np.ndarray]) -> dict:
    """Calibration and band report. Call after ``build``: the test labels are read for evaluation only."""
    iso, b = bundle["isotonic"], bundle["bands"]
    return {"ece_bins": ECE_BINS, "ece_binning": "equal-count bins of the ranked probability",
            "thresholds_raw": {"high": b.high, "medium": b.medium},
            "thresholds_calibrated": {"high": float(iso.predict([b.high])[0]), "medium": float(iso.predict([b.medium])[0])},
            "planned_shares": {"high": b.high_share, "medium": b.medium_share},
            "validation": _month(y_valid, preds["valid_raw"], bundle) | {"note": "in-sample: the calibrator and bands were fitted here"},
            "test": _month(y_test, preds["test_raw"], bundle) | {"note": "evaluation only: nothing was fitted or chosen here"}}


def same_builder(a, b) -> tuple[bool, str]:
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


def compare(new: dict, old: dict | None, preds: dict[str, np.ndarray], old_name: str = "model_bundle.pkl") -> dict:
    """Check the new bundle against an existing one. Calibrated probabilities and bands are compared
    on the saved raw scores of both months; no label is read."""
    if old is None:
        return {"match": False, "checks": [], "note": f"no serving bundle ({old_name}) to compare with"}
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
    ok, detail = same_builder(new["builder"], old["builder"])
    check("feature builder (fitted on the training window)", ok, detail)
    return {"match": all(c["match"] for c in checks), "checks": checks}
