"""Is a pipeline stage complete? The resume check behind ``phase2`` and ``phase2b``.

A stage counts as complete only when EVERY file it writes exists and reads back as the right
kind of file. ``info.json`` alone is not enough: Git tracks the ``info.json`` files, while the
models and predictions are git-ignored, so a fresh clone holds the metadata of every stage and
none of its results.

Kinds of output and what "reads back" means:

=============  ==========================================================================
``json``       parses to a JSON object; ``keys`` (optional) must all be present
``columns``    a JSON object whose ``columns`` entry is a non-empty list
``npz``        opens with NumPy (no pickles); ``keys`` (optional) must all be present, and every
               ``<part>_idx`` / ``<part>_raw`` pair has the same length
``npy``        a NumPy array file whose header can be read
``lgbm``       a LightGBM text model: starts with ``tree`` and declares ``version=``
``pickle``     non-empty and starts with the pickle protocol marker (it is not unpickled)
``csv``        non-empty with a header line
=============  ==========================================================================

Only file structure is checked, never a number inside: the check decides whether to skip a
stage, it does not evaluate anything.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PREDS = ("valid_idx", "valid_raw", "test_idx", "test_raw")      # every scored-split prediction file


def _json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def problem(path: Path, kind: str, keys: tuple[str, ...] = ()) -> str | None:
    """None when ``path`` exists and reads back as ``kind``; otherwise a short reason."""
    path = Path(path)
    if not path.is_file():
        return f"missing {path.name}"
    if path.stat().st_size == 0:
        return f"empty {path.name}"
    try:
        if kind == "json":
            obj = _json(path)
            if not isinstance(obj, dict):
                return f"{path.name} is not a JSON object"
            lacking = [k for k in keys if k not in obj]
            if lacking:
                return f"{path.name} lacks {', '.join(lacking)}"
        elif kind == "columns":
            obj = _json(path)
            if not isinstance(obj, dict) or not isinstance(obj.get("columns"), list) or not obj["columns"]:
                return f"{path.name} has no column list"
        elif kind == "npz":
            with np.load(path, allow_pickle=False) as z:
                names = set(z.files)
                lacking = [k for k in keys if k not in names]
                if lacking:
                    return f"{path.name} lacks {', '.join(lacking)}"
                if not names:
                    return f"{path.name} holds no arrays"
                for part in ("valid", "test"):
                    i, r = f"{part}_idx", f"{part}_raw"
                    if i in names and r in names and z[i].shape[0] != z[r].shape[0]:
                        return f"{path.name}: {i} and {r} differ in length"
        elif kind == "npy":
            np.load(path, mmap_mode="r", allow_pickle=False)
        elif kind == "lgbm":
            with open(path, encoding="utf-8", errors="replace") as f:
                head = f.read(4096)
            if not head.startswith("tree") or "version=" not in head:
                return f"{path.name} is not a LightGBM text model"
        elif kind == "pickle":
            with open(path, "rb") as f:
                if f.read(1) != b"\x80":
                    return f"{path.name} is not a pickle"
        elif kind == "csv":
            with open(path, encoding="utf-8", errors="replace") as f:
                if not f.readline().strip():
                    return f"{path.name} has no header"
        else:
            raise ValueError(f"unknown output kind '{kind}'")
    except ValueError as exc:
        if "unknown output kind" in str(exc):
            raise
        return f"{path.name} unreadable ({exc.__class__.__name__})"
    except (OSError, EOFError, KeyError, json.JSONDecodeError) as exc:
        return f"{path.name} unreadable ({exc.__class__.__name__})"
    return None


def problems(directory: Path, outputs: dict[str, str | tuple]) -> list[str]:
    """Reasons the stage in ``directory`` is incomplete (empty list = complete).

    ``outputs`` maps a file name (relative to ``directory``) to its kind, or to
    ``(kind, required_keys)``."""
    out = []
    for name, spec in outputs.items():
        kind, keys = (spec, ()) if isinstance(spec, str) else (spec[0], tuple(spec[1]))
        p = problem(Path(directory) / name, kind, keys)
        if p:
            out.append(p)
    return out


def complete(directory: Path, outputs: dict[str, str | tuple]) -> bool:
    return not problems(directory, outputs)


# --------------------------------------------------------------------------- the outputs of each stage
INFO = ("json", ("valid", "test"))


def fit_outputs(save_model: bool) -> dict:
    """``phase2._fit_and_save``: metadata and predictions, plus the model file and columns when saved."""
    out = {"info.json": INFO, "preds.npz": ("npz", PREDS)}
    if save_model:
        out |= {"model.txt": "lgbm", "columns.json": "columns"}
    return out


LR_OUTPUTS = {"info.json": INFO, "preds.npz": ("npz", PREDS), "coefficients.csv": "csv"}
SHAP_OUTPUTS = {"families.pkl": "pickle"}
FEATURE_OUTPUTS = {"X.npy": "npy", "meta.pkl": "pickle", "summary.json": "json"}
CALIBRATE_OUTPUTS = {"model_bundle.pkl": "pickle", "model_bundle_check.pkl": "pickle",          # in artifacts/phase2
                     "model_bundle_check.json": ("json", ("match", "checks", "calibration"))}
GROUPS_OUTPUTS = {"phase2_feature_groups.csv": "csv", "phase2_identity_groups.csv": "csv",          # in reports/tables
                  "phase2_entity_groups_v2.csv": "csv", "phase2_groups_check.json": ("json", ("checks", "passed"))}
VARIANTS_OUTPUTS = {"phase2_variants.csv": "csv", "phase2_variants.json": ("json", ("variants",))}  # in reports/tables

PHASE2B_OUTPUTS = {
    "novelty": {"info.json": "json", "preds.npz": ("npz", ("combined_test_raw",))},
    "iforest": {"info.json": ("json", ("variants",)), "preds.npz": ("npz", ("feature_all_rows",))},
    "iforest_feature": {"info.json": INFO, "preds.npz": ("npz", PREDS)},
    "lr_variants": {"info.json": ("json", ("variants",))},          # this stage writes no predictions
    "lr_v2": {"info.json": INFO, "preds.npz": ("npz", PREDS)},
}
