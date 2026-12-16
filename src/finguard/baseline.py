"""Baseline manifest and environment lock: protect what exists before anything new is built.

    python -m finguard.baseline create         # write reports/audit/baseline_manifest.json (never overwrites)
    python -m finguard.baseline check          # current files vs the manifest; exit 1 if a protected file
                                               # changed or vanished, or the test-month IDs differ
    python -m finguard.baseline environment    # write requirements-lock.txt + reports/audit/environment.json
    python -m finguard.baseline environment --compare   # installed versions vs the lock (exit 1 on a
                                               # difference in a package that affects the model)
    python -m finguard.baseline models         # does each registered model file match its registered SHA-256?

The manifest records, at one moment:

* SHA-256 and size of every file under ``artifacts/`` and ``reports/tables/``, and whether Git
  tracks it (models, predictions and pickles are git-ignored, so only the manifest proves they
  have not changed);
* the test month's transaction IDs, sorted, as exact runs of consecutive IDs plus a SHA-256 of
  the whole list (``test_ids()``); the gate refuses to pass when they differ (``gate_check()``);
* the Git commit, branch and uncommitted paths;
* model identifiers (registry entries and aliases, the selected encoding, the serving bundle) and
  dataset identifiers (raw-file MD5s and shapes from the ingest manifest, the feature cache);
* a short summary of the Python environment.

Nothing here reads a label or changes a file outside ``reports/audit/`` and the lock file.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np

from finguard import config, split

AUDIT_DIR = config.ROOT / "reports" / "audit"
MANIFEST = AUDIT_DIR / "baseline_manifest.json"
ENVIRONMENT = AUDIT_DIR / "environment.json"
LOCK = config.ROOT / "requirements-lock.txt"
PROTECTED = ("artifacts", "reports/tables")
LOCK_GROUPS = ("dev", "api", "mlops", "kb", "agents")
MODEL_PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "lightgbm")    # their versions can change the model
SKIP_NAMES = {".DS_Store", "Thumbs.db"}


# --------------------------------------------------------------------------- helpers
def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _git(*args: str, root: Path = config.ROOT) -> str | None:
    try:
        p = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return p.stdout if p.returncode == 0 else None


def git_info(root: Path = config.ROOT) -> dict:
    commit = _git("rev-parse", "HEAD", root=root)
    if commit is None:
        return {"commit": None, "note": "not a Git checkout"}
    status = _git("status", "--porcelain", root=root) or ""
    return {"commit": commit.strip(), "branch": (_git("rev-parse", "--abbrev-ref", "HEAD", root=root) or "").strip(),
            "dirty": bool(status.strip()), "uncommitted": [line[3:] for line in status.splitlines() if line.strip()]}


def _git_tracked(root: Path = config.ROOT) -> set[str]:
    out = _git("ls-files", "-z", root=root)
    return set(out.split("\0")) - {""} if out else set()


def files_under(dirs: tuple[str, ...] = PROTECTED, root: Path = config.ROOT) -> dict[str, dict]:
    tracked = _git_tracked(root)
    out = {}
    for d in dirs:
        base = Path(root) / d
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.name not in SKIP_NAMES and "__pycache__" not in p.parts:
                rel = p.relative_to(root).as_posix()
                out[rel] = {"bytes": p.stat().st_size, "sha256": sha256(p), "in_git": rel in tracked}
    return out


# --------------------------------------------------------------------------- test-month IDs
def test_ids(day: np.ndarray, transaction_id: np.ndarray, scheme: str = "main") -> dict:
    """The test month's transaction IDs, sorted: exact runs of consecutive IDs and a SHA-256 of the list.

    The hash is SHA-256 of the sorted IDs written as decimal numbers joined by newlines."""
    lo, hi = split.SCHEMES[scheme]["test"]
    day = np.asarray(day)
    ids = np.sort(np.asarray(transaction_id, dtype="int64")[(day >= lo) & (day <= hi)])
    if len(ids) and len(np.unique(ids)) != len(ids):
        raise ValueError("duplicate transaction IDs in the test month")
    breaks = np.flatnonzero(np.diff(ids) != 1) if len(ids) else np.array([], dtype=int)
    starts = np.r_[0, breaks + 1] if len(ids) else np.array([], dtype=int)
    ends = np.r_[breaks, len(ids) - 1] if len(ids) else np.array([], dtype=int)
    return {"scheme": scheme, "days": [int(lo), int(hi)], "count": int(len(ids)),
            "first": int(ids[0]) if len(ids) else None, "last": int(ids[-1]) if len(ids) else None,
            "runs": [[int(ids[a]), int(ids[b])] for a, b in zip(starts, ends)],
            "sha256": hashlib.sha256("\n".join(map(str, ids.tolist())).encode()).hexdigest()}


def test_ids_from_interim() -> dict:
    from finguard.data.ingest import load_table
    t = load_table("train", columns=[config.KEY, "day"])
    return test_ids(t["day"].to_numpy(), t[config.KEY].to_numpy())


def same_test_ids(a: dict, b: dict) -> bool:
    return all(a.get(k) == b.get(k) for k in ("scheme", "days", "count", "sha256"))


def gate_check(day: np.ndarray, transaction_id: np.ndarray, manifest: Path = MANIFEST) -> tuple[bool, str]:
    """For the model gate: the test month of the data being evaluated is the protected one."""
    cur = test_ids(day, transaction_id)
    if not Path(manifest).exists():
        return False, (f"no baseline manifest at {Path(manifest).relative_to(config.ROOT).as_posix()}: "
                       "create it with `python -m finguard.baseline create`")
    base = json.loads(Path(manifest).read_text(encoding="utf-8")).get("test_ids") or {}
    ok = same_test_ids(cur, base)
    detail = (f"{cur['count']:,} IDs {cur['first']}-{cur['last']}, sha256 {cur['sha256'][:12]}..."
              + (" = baseline" if ok else f" vs baseline {base.get('count')} IDs, sha256 {str(base.get('sha256'))[:12]}..."))
    return ok, detail


# --------------------------------------------------------------------------- identifiers
def _json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else None


def model_identifiers(root: Path = config.ROOT) -> dict:
    reg = _json(root / "artifacts" / "registry.json") or {"models": [], "aliases": {}}
    models = []
    for m in reg.get("models", []):
        f = root / m.get("model_file", "")
        present = f.is_file()
        models.append({"model_id": m.get("model_id"), "model_file": m.get("model_file"), "registered_sha256": m.get("model_sha256"),
                       "file_present": present, "file_matches_registry": (sha256(f) == m.get("model_sha256")) if present else None,
                       "data_manifest_sha256": m.get("data_manifest_sha256"), "code": m.get("code"),
                       "best_iteration": m.get("best_iteration")})
    bundle = root / "artifacts" / "phase2" / "model_bundle.pkl"
    return {"registry": models, "aliases": reg.get("aliases", {}),
            "selection": _json(root / "artifacts" / "phase2" / "selection.json"),
            "serving_bundle": {"path": "artifacts/phase2/model_bundle.pkl", "present": bundle.is_file(),
                               "sha256": sha256(bundle) if bundle.is_file() else None}}


def dataset_identifiers(root: Path = config.ROOT) -> dict:
    man_path = config.INTERIM_DIR / "manifest.json"
    man = _json(man_path)
    out: dict = {"interim_manifest": None, "feature_cache": {}}
    if man:
        out["interim_manifest"] = {"sha256": sha256(man_path), "time_origin_seconds": man.get("time_origin_seconds"),
                                   "storage": man.get("storage"), "train_shape": man.get("train_shape"),
                                   "test_shape": man.get("test_shape"),
                                   "raw_files": {k: {kk: v.get(kk) for kk in ("bytes", "md5", "md5_matches_release", "shape")}
                                                 for k, v in (man.get("files") or {}).items()}}
    from finguard.models import dataset
    for name in ("main_numeric", "main_category", "label_delay_30d_numeric"):
        d = dataset.PROCESSED_DIR / name
        if (d / "summary.json").exists():
            out["feature_cache"][name] = {"summary": _json(d / "summary.json"),
                                          "files": {f.name: {"bytes": f.stat().st_size, "sha256": sha256(f)}
                                                    for f in sorted(d.iterdir()) if f.is_file()}}
    return out


# --------------------------------------------------------------------------- environment
def _pyproject() -> dict:
    import tomllib
    return tomllib.loads((config.ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def closure(requirements: list[str]) -> tuple[dict[str, tuple[str, str]], list[str]]:
    """Installed distributions behind ``requirements`` and everything they require (markers evaluated
    for this machine). Returns {canonical name: (name, version)} and the requirements not installed."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    found: dict[str, tuple[str, str]] = {}
    missing: list[str] = []
    todo = [Requirement(r) for r in requirements]
    while todo:
        req = todo.pop()
        key = canonicalize_name(req.name)
        if key in found or req.name in missing:
            continue
        try:
            dist = metadata.distribution(req.name)
        except metadata.PackageNotFoundError:
            missing.append(req.name)
            continue
        version = dist.version
        if from_source(req.name):                       # a checkout's metadata can be stale: trust the module
            version = _module_version(req.name) or version
        found[key] = (req.name, version)                # the name the project (or a dependency) asks for
        extras = set(req.extras) | {""}
        for r in dist.requires or []:
            rr = Requirement(r)
            if rr.marker is None or any(rr.marker.evaluate({"extra": e}) for e in extras):
                todo.append(rr)
    return found, sorted(set(missing), key=str.lower)


def from_source(name: str) -> bool:
    """True when the installed distribution does not live in a site-packages folder (a source checkout
    put on the path, as in an environment where pip could not reach PyPI)."""
    try:
        where = str(metadata.distribution(name).locate_file(""))
    except metadata.PackageNotFoundError:
        return False
    return "site-packages" not in where and "dist-packages" not in where


def _module_version(name: str) -> str | None:
    import importlib
    try:
        return str(importlib.import_module(name.replace("-", "_").lower()).__version__)
    except Exception:
        return None


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def training_config() -> dict:
    from finguard.models import lgbm
    sig = inspect.signature(lgbm.train).parameters
    params = dict(lgbm.BASE_PARAMS)
    return {"lightgbm_params": params, "lightgbm_threads": params["num_threads"],
            "FINGUARD_THREADS": os.environ.get("FINGUARD_THREADS"),
            "num_boost_round": sig["num_boost_round"].default if "num_boost_round" in sig else None,
            "early_stopping_rounds": sig["early_stopping"].default if "early_stopping" in sig else None,
            "seeds": {"seed": config.RANDOM_SEED, "bagging_seed": config.RANDOM_SEED + 1,
                      "feature_fraction_seed": config.RANDOM_SEED + 2, "data_random_seed": config.RANDOM_SEED + 3},
            "split_days": {k: list(v) for k, v in config.SPLIT_DAYS.items()}}


RAG_PACKAGES = ("sentence-transformers", "transformers", "tokenizers", "torch", "huggingface-hub")


def rag_config() -> dict:
    """What the retrieval results depend on besides the corpus: packages, model names and revisions,
    chunking and fusion settings. A model without a pinned revision is reported as such."""
    import importlib
    out: dict = {"packages": {p: _version(p) for p in RAG_PACKAGES}}
    try:
        chunk = importlib.import_module("finguard.rag.chunk")
        retrieve = importlib.import_module("finguard.rag.retrieve")
        index = importlib.import_module("finguard.rag.index")
    except Exception as exc:                                     # the RAG modules are optional in some installs
        return out | {"error": f"{exc.__class__.__name__}: {exc}"}
    out["chunking"] = {k: getattr(chunk, k) for k in ("TARGET", "MAX_TOKENS", "MIN_TOKENS", "OVERLAP", "MERGE_BELOW") if hasattr(chunk, k)}
    out["retrieval"] = {"rrf_k": getattr(retrieve, "RRF_K", None), "candidates": getattr(retrieve, "CANDIDATES", None),
                        "variants": list(getattr(retrieve, "VARIANTS", ()))}
    try:                                                         # corpus/retrieval_pins.json (Phase E)
        pins = importlib.import_module("finguard.rag.pins")
        cur = pins.load()
        names = {"embedder": cur.get("serving", {}).get("embedder") or "lsa",
                 "reranker": os.environ.get("FINGUARD_RERANKER") or cur.get("serving", {}).get("reranker") or "lexical"}
        out["models"] = {k: {"name": n, "revision": pins.revision(n) if pins.is_model(n) else None,
                             "weights": pins.is_model(n)} for k, n in names.items()}
        out["chunking"]["version"] = getattr(chunk, "DEFAULT_VERSION", "v1")
    except Exception:                                            # older checkouts without the pins module
        emb = getattr(index, "EMBEDDER_MODEL", "intfloat/multilingual-e5-small")
        out["models"] = {"embedder": {"name": emb, "revision": getattr(index, "EMBEDDER_REVISION", None), "weights": True},
                         "reranker": {"name": os.environ.get("FINGUARD_RERANKER") or getattr(retrieve, "RERANKER_MODEL", None),
                                      "revision": getattr(retrieve, "RERANKER_REVISION", None), "weights": True}}
    unpinned = [k for k, m in out["models"].items() if m["name"] and m.get("weights") and not m["revision"]]
    out["unpinned_models"] = unpinned
    return out


def seeds() -> dict:
    """Every fixed seed a reported number depends on."""
    from finguard import phase2
    return {"lightgbm": training_config()["seeds"], "retrain_seeds": list(phase2.SEEDS_RETRAIN),
            "shap_sample": {"seed": config.RANDOM_SEED, "rows": phase2.SHAP_SAMPLE},
            "bootstrap": {"seed": 0, "resamples": 1000, "note": "evaluation.metrics.bootstrap / paired_difference default"},
            "random_seed": config.RANDOM_SEED}


def environment_summary() -> dict:
    return {"python": platform.python_version(), "implementation": platform.python_implementation(),
            "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "packages": {p: _version(p) for p in MODEL_PACKAGES + ("pyarrow", "pandera")},
            "lightgbm_threads": training_config()["lightgbm_threads"]}


def environment(verified_model: Path | None = None) -> dict:
    p = _pyproject()
    reqs = list(p["dependencies"]) + [r for g in LOCK_GROUPS for r in p.get("optional-dependencies", {}).get(g, [])]
    found, missing = closure(reqs)
    env = {"captured": time.strftime("%Y-%m-%d %H:%M:%S"), **environment_summary(),
           "training": training_config(), "seeds": seeds(), "rag": rag_config(),
           "locked": {n: v for n, v in sorted(found.values(), key=lambda nv: nv[0].lower())},
           "from_source_checkouts": sorted((n for n, _ in found.values() if from_source(n)), key=str.lower),
           "not_installed": missing}
    if verified_model is not None:
        reg = _json(config.ROOT / "artifacts" / "registry.json") or {}
        champ = reg.get("aliases", {}).get("champion")
        entry = next((m for m in reg.get("models", []) if m.get("model_id") == champ), {})
        got = sha256(verified_model)
        env["verification"] = {"model_file_checked": str(verified_model), "sha256": got, "champion": champ,
                               "champion_sha256": entry.get("model_sha256"), "matches_champion": got == entry.get("model_sha256"),
                               "note": "the file was retrained in this environment and compared with the registered champion"}
    return env


def lock_text(env: dict) -> str:
    v = env.get("verification") or {}
    head = [
        "# FinGuard AI dependency lock (written by `python -m finguard.baseline environment`).",
        f"# Captured {env['captured']} on Python {env['python']} ({env['implementation']}), {env['platform']},",
        f"# {env['cpu_count']} CPU cores, LightGBM threads {env['lightgbm_threads']} (FINGUARD_THREADS).",
    ]
    if v:
        head.append(f"# This environment retrained {v['champion']} to model SHA-256 {v['sha256'][:16]}... "
                    f"({'identical to' if v['matches_champion'] else 'DIFFERENT from'} the registered champion).")
    head += [
        "# Pinned: the project's dependencies (core + dev, api, mlops, kb, agents) and what they require, as",
        "# installed there; platform-specific extras of other systems (e.g. colorama, tzdata on Windows) are",
        "# left to pip. Install into a NEW virtual environment, then the project without dependencies:",
        "#   python -m pip install -r requirements-lock.txt",
        "#   python -m pip install -e . --no-deps",
        "# Check an existing environment against this file: python -m finguard.baseline environment --compare",
    ]
    if env.get("from_source_checkouts"):
        head += ["# There, these came from source checkouts of the same release tags, not from PyPI wheels: "
                 + ", ".join(env["from_source_checkouts"]) + ".",
                 "# LightGBM is compiled code: after installing the wheel, retrain and compare the model SHA-256."]
    if env["not_installed"]:
        head.append("# Not installed in that environment, so not pinned: " + ", ".join(env["not_installed"]))
    lines = [f"{n}=={ver}" + (f"; {PLATFORM_MARKERS[n.lower()]}" if n.lower() in PLATFORM_MARKERS else "")
             for n, ver in env["locked"].items()]
    return "\n".join(head + [""] + lines) + "\n"


# Packages that exist on some systems only: pinned with a marker so the lock installs everywhere.
PLATFORM_MARKERS = {"uvloop": 'sys_platform != "win32"'}


def read_lock(path: Path = LOCK) -> dict[str, str]:
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].split(";", 1)[0].strip()
        if "==" in line:
            n, v = line.split("==", 1)
            out[n.strip()] = v.strip()
    return out


def compare_environment(lock: Path = LOCK, env_file: Path = ENVIRONMENT) -> tuple[list[dict], bool]:
    """Installed versions vs the lock. ``ok`` is False when a model-affecting package, the Python
    minor version or the LightGBM thread count differs."""
    from packaging.utils import canonicalize_name
    rows, ok = [], True
    for name, want in read_lock(lock).items():
        have = _version(name)
        if have is not None and from_source(name):
            have = _module_version(name) or have
        if have != want:
            critical = canonicalize_name(name) in {canonicalize_name(p) for p in MODEL_PACKAGES}
            rows.append({"package": name, "locked": want, "installed": have, "affects_model": critical})
            ok = ok and not critical
    rec = _json(env_file) or {}
    if rec.get("python") and rec["python"].rsplit(".", 1)[0] != platform.python_version().rsplit(".", 1)[0]:
        rows.append({"package": "python", "locked": rec["python"], "installed": platform.python_version(), "affects_model": True})
        ok = False
    threads = training_config()["lightgbm_threads"]
    if rec.get("lightgbm_threads") is not None and rec["lightgbm_threads"] != threads:
        rows.append({"package": "LightGBM threads", "locked": rec["lightgbm_threads"], "installed": threads, "affects_model": True})
        ok = False
    return rows, ok


# --------------------------------------------------------------------------- manifest
def build_manifest(root: Path = config.ROOT, ids: dict | None = None) -> dict:
    return {"manifest_version": 1, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "purpose": "baseline before P0 changes: any later change to these files or to the test month must be deliberate",
            "git": git_info(root), "environment": environment_summary(), "protected_dirs": list(PROTECTED),
            "files": files_under(PROTECTED, root), "test_ids": ids if ids is not None else test_ids_from_interim(),
            "model": model_identifiers(root), "dataset": dataset_identifiers(root)}


def create(path: Path = MANIFEST, replace: bool = False, root: Path = config.ROOT, ids: dict | None = None) -> Path:
    """Write the manifest. An existing one is never overwritten: with ``replace`` it is kept under a
    dated name first."""
    path = Path(path)
    if path.exists():
        if not replace:
            raise FileExistsError(f"{path} exists; a baseline is written once (use --replace to keep it and write a new one)")
        path.rename(path.with_name(f"{path.stem}.superseded-{time.strftime('%Y%m%d-%H%M%S')}{path.suffix}"))
    man = build_manifest(root, ids)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(man, indent=1), encoding="utf-8")
    return path


REGISTRY_FILE = "artifacts/registry.json"
_REG_FIELDS = ("model_file", "registered_sha256", "data_manifest_sha256", "code", "best_iteration")


def registry_appended(old_model: dict, root: Path = config.ROOT) -> bool:
    """True when the registry only gained entries: every model of the manifest is still there with the
    same file, SHA-256, data, code and best iteration, and the champion alias is unchanged."""
    if not old_model or "registry" not in old_model:
        return False
    cur = model_identifiers(root)
    now = {m["model_id"]: m for m in cur["registry"]}
    for m in old_model["registry"]:
        c = now.get(m["model_id"])
        if c is None or any(c.get(k) != m.get(k) for k in _REG_FIELDS):
            return False
    return cur["aliases"].get("champion") == old_model.get("aliases", {}).get("champion")


def check(path: Path = MANIFEST, root: Path = config.ROOT, ids: dict | None = None) -> dict:
    """Compare what exists now with the manifest. Changed or missing protected files and different
    test-month IDs are problems; new files are listed but allowed."""
    base = json.loads(Path(path).read_text(encoding="utf-8"))
    now = files_under(tuple(base.get("protected_dirs", PROTECTED)), root)
    old = base["files"]
    changed = sorted(f for f in old if f in now and now[f]["sha256"] != old[f]["sha256"])
    missing = sorted(f for f in old if f not in now)
    new = sorted(f for f in now if f not in old)
    appended = []
    if REGISTRY_FILE in changed and registry_appended(base.get("model", {}), root):
        changed.remove(REGISTRY_FILE)                     # new entries only: the champion entry and alias are as recorded
        appended.append(REGISTRY_FILE)
    cur_ids = ids if ids is not None else test_ids_from_interim()
    ids_ok = same_test_ids(cur_ids, base["test_ids"])
    git_now = git_info(root)
    return {"manifest": str(path), "baseline_commit": base.get("git", {}).get("commit"), "current_commit": git_now.get("commit"),
            "files_checked": len(old), "unchanged": len(old) - len(changed) - len(missing) - len(appended), "changed": changed,
            "missing": missing, "new": new, "appended": appended, "test_ids_unchanged": ids_ok,
            "test_ids": {"baseline": {k: base["test_ids"].get(k) for k in ("count", "first", "last", "sha256")},
                         "current": {k: cur_ids.get(k) for k in ("count", "first", "last", "sha256")}},
            "valid": not changed and not missing and ids_ok}


# --------------------------------------------------------------------------- command line
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create", help="write the baseline manifest")
    c.add_argument("--out", type=Path, default=MANIFEST)
    c.add_argument("--replace", action="store_true", help="keep the existing manifest under a dated name and write a new one")
    k = sub.add_parser("check", help="compare the current files with the manifest")
    k.add_argument("--manifest", type=Path, default=MANIFEST)
    e = sub.add_parser("environment", help="write the lock file and environment record, or --compare against them")
    e.add_argument("--compare", action="store_true")
    e.add_argument("--lock", type=Path, default=LOCK)
    e.add_argument("--record", type=Path, default=ENVIRONMENT)
    e.add_argument("--verified-model", type=Path, default=None,
                   help="a model file retrained in this environment, compared with the registered champion")
    e.add_argument("--replace", action="store_true")
    sub.add_parser("models", help="registered model files vs their registered SHA-256 (exit 1 on a mismatch)")
    a = ap.parse_args()

    if a.cmd == "models":
        ident = model_identifiers()
        bad = False
        for m in ident["registry"]:
            aliases = [k for k, v in ident["aliases"].items() if v == m["model_id"]]
            state = ("not on this machine" if not m["file_present"] else
                     "matches the registry" if m["file_matches_registry"] else "DIFFERS from the registry")
            bad = bad or (m["file_present"] and not m["file_matches_registry"])
            print(f"{m['model_id']}{' (' + ', '.join(aliases) + ')' if aliases else ''}: {m['model_file']} {state} "
                  f"(registered sha256 {str(m['registered_sha256'])[:16]}...)")
        sys.exit(1 if bad else 0)

    if a.cmd == "create":
        p = create(a.out, a.replace)
        man = json.loads(p.read_text(encoding="utf-8"))
        t = man["test_ids"]
        print(f"wrote {p}: {len(man['files'])} files under {', '.join(man['protected_dirs'])}; "
              f"test month {t['count']:,} IDs {t['first']}-{t['last']} sha256 {t['sha256']}; commit {man['git'].get('commit')}")
        if man["git"].get("dirty"):
            print(f"note: {len(man['git']['uncommitted'])} uncommitted path(s) recorded in the manifest")
    elif a.cmd == "check":
        r = check(a.manifest)
        print(f"{r['files_checked']} protected files: {r['unchanged']} unchanged, {len(r['changed'])} changed, "
              f"{len(r['missing'])} missing; {len(r['new'])} new (allowed)"
              + (f"; {len(r['appended'])} appended (allowed)" if r.get("appended") else ""))
        for kind in ("changed", "missing"):
            for f in r[kind]:
                print(f"  {kind}: {f}")
        for f in r.get("appended", []):
            print(f"  appended: {f} (new entries only; champion entry and alias unchanged)")
        for f in r["new"]:
            print(f"  new: {f}")
        print("test-month IDs:", "unchanged" if r["test_ids_unchanged"] else f"DIFFERENT {r['test_ids']}")
        print("BASELINE", "VALID" if r["valid"] else "VIOLATED")
        sys.exit(0 if r["valid"] else 1)
    else:
        if a.compare:
            rows, ok = compare_environment(a.lock, a.record)
            if not rows:
                print("installed versions match the lock")
            for r in rows:
                print(f"  {'MODEL ' if r['affects_model'] else '      '}{r['package']}: locked {r['locked']}, installed {r['installed']}")
            print("ENVIRONMENT", "OK" if ok else "DIFFERS in a package that can change the model")
            sys.exit(0 if ok else 1)
        for f in (a.lock, a.record):
            if Path(f).exists() and not a.replace:
                raise SystemExit(f"{f} exists; pass --replace to rewrite it")
        env = environment(a.verified_model)
        Path(a.record).parent.mkdir(parents=True, exist_ok=True)
        Path(a.record).write_text(json.dumps(env, indent=1), encoding="utf-8")
        Path(a.lock).write_text(lock_text(env), encoding="utf-8")
        print(f"wrote {a.lock} ({len(env['locked'])} pinned packages) and {a.record}")
        if env.get("verification"):
            print("champion check:", "identical" if env["verification"]["matches_champion"] else "DIFFERENT")


if __name__ == "__main__":
    main()
