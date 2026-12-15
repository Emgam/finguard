"""Stage fingerprints: when may a pipeline stage be skipped, and what produced its outputs.

A stage is skipped only when ALL of these hold (``status``):

1. every output exists and reads back (``finguard.stage_outputs``: structure, keys, lengths);
2. a fingerprint was recorded when the stage last ran (``artifacts/fingerprints/<stage>.json``);
3. every output still has the SHA-256 recorded then (integrity: nothing truncated, edited or replaced);
4. the stage's configuration is unchanged (parameters, seed, split windows, input columns ...);
5. its upstream inputs are unchanged (SHA-256 of each file it reads, e.g. the feature cache);
6. its code is unchanged (SHA-256 of every ``finguard`` module its computation imports, found by
   reading the imports; orchestration in ``phase2.py`` is left to DVC, which depends on that file).

Otherwise the stage reruns, with one exception. If an output is a protected baseline file (listed
in ``reports/audit/baseline_manifest.json``), rerunning would overwrite a historical result, so the
stage stops with ``StageBlocked`` and says why; ``--force`` overwrites deliberately. Outputs that
predate fingerprints are accepted when they match the baseline manifest byte for byte;
``python -m finguard.phase2 --adopt`` (and ``phase2_eval --adopt``) records their fingerprints.

A protected output that is MISSING also stops the stage (restore it with ``dvc checkout`` or
``tools/restore_baseline.py``), except in reproduction mode: on a clean clone the manifest is in Git
but the models are not, so ``FINGUARD_REPRODUCE=1`` lets the stages rebuild them; compare the result
with ``python -m finguard.baseline check`` and ``tools/compare_models.py``. An output the stage never
overwrites once it exists (``preserve``, e.g. the serving bundle) is checked against the manifest but
never blocks a rerun.

The library versions are recorded with each fingerprint but not compared: a different LightGBM
build is reported by ``python -m finguard.baseline environment --compare``, not by forcing reruns.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import platform
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from finguard import config
from finguard import stage_outputs as SO

FINGERPRINT_DIR = Path(config.ROOT / "artifacts" / "fingerprints")
SCHEMA = 1
PACKAGE = Path(__file__).resolve().parent          # src/finguard
MODEL_PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "lightgbm")


class StageBlocked(RuntimeError):
    """A stage would have to rerun, but its outputs are protected baseline files."""


@dataclass
class Stage:
    """What a stage writes, how it is configured, what it reads and which code computes it."""
    name: str                                   # unique: lgbm_numeric, features_main_numeric, calibrate ...
    directory: Path                             # outputs are relative to this directory
    outputs: dict                               # stage_outputs spec: file -> kind or (kind, keys)
    config: dict = field(default_factory=dict)  # JSON-serialisable; canonicalised before hashing
    upstream: list = field(default_factory=list)   # files or directories the stage reads
    code: list = field(default_factory=list)       # finguard module names, e.g. "finguard.models.lgbm"
    preserve: tuple = ()                        # outputs the stage never overwrites once they exist

    @property
    def path(self) -> Path:
        return FINGERPRINT_DIR / f"{self.name}.json"


# --------------------------------------------------------------------------- hashing
_HASH_CACHE: dict[tuple[str, int, int], str] = {}


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    """SHA-256 of a file, cached per (path, size, mtime) within the process."""
    path = Path(path)
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _HASH_CACHE:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(chunk), b""):
                h.update(block)
        _HASH_CACHE[key] = h.hexdigest()
    return _HASH_CACHE[key]


def canonical(obj) -> str:
    """Stable JSON text: sorted keys, tuples as lists, numpy scalars as numbers."""
    def default(o):
        if hasattr(o, "tolist"):
            return o.tolist()
        if isinstance(o, (set, frozenset)):
            return sorted(o)
        if isinstance(o, Path):
            return o.as_posix()
        raise TypeError(f"not serialisable in a fingerprint: {type(o).__name__}")
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=default)


def digest(obj) -> str:
    return hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


def _rel(path: Path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(Path(config.ROOT).resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def _recorded_outputs(directory: Path) -> dict[str, str] | None:
    """Output hashes recorded by the stage that writes ``directory`` (None when no fingerprint names it)."""
    rel = _rel(directory)
    if not FINGERPRINT_DIR.is_dir():
        return None
    for f in sorted(FINGERPRINT_DIR.glob("*.json")):
        try:
            fp = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if fp.get("directory") == rel and fp.get("outputs"):
            return {f"{rel}/{n}": h for n, h in sorted(fp["outputs"].items())}
    return None


def upstream_hashes(paths: list) -> dict[str, str]:
    """SHA-256 of each upstream input.

    A file is hashed. A directory written by a fingerprinted stage (a feature cache) is identified
    by the output hashes that stage recorded, so a 1 GB matrix is not re-read for every check and a
    cache that was deleted and rebuilt identically counts as unchanged; that stage's own check
    catches a cache that changed after it was recorded. Any other directory is hashed file by file."""
    out = {}
    for p in paths:
        p = Path(p)
        if p.is_dir() or not p.suffix:
            rec = _recorded_outputs(p)
            if rec is not None:
                out |= rec
                continue
            files = sorted(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else []
            if not files:
                out[_rel(p) + "/"] = "missing"
            for f in files:
                out[_rel(f)] = sha256(f)
        else:
            out[_rel(p)] = sha256(p) if p.exists() else "missing"
    return out


# --------------------------------------------------------------------------- code closure
def _module_file(module: str) -> Path | None:
    rel = module.split(".")[1:]
    base = PACKAGE.joinpath(*rel) if rel else PACKAGE
    for cand in (base.with_suffix(".py"), base / "__init__.py"):
        if cand.is_file():
            return cand
    return None


def _imports(path: Path, module: str) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    pkg = module if path.name == "__init__.py" else module.rsplit(".", 1)[0]
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names if a.name.split(".")[0] == "finguard"}
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:                                    # relative import
                parts = pkg.split(".")[: len(pkg.split(".")) - node.level + 1]
                base = ".".join(parts + ([base] if base else []))
            if base.split(".")[0] != "finguard":
                continue
            found.add(base)
            for a in node.names:                              # from finguard import config -> finguard.config
                if _module_file(f"{base}.{a.name}"):
                    found.add(f"{base}.{a.name}")
    return found


ORCHESTRATION = ("finguard.phase2", "finguard.phase2b", "finguard.phase2_eval", "finguard.fingerprint",
                 "finguard.baseline", "finguard.stage_outputs", "finguard.registry", "finguard.gate", "finguard.mlops")


def _orchestration(module: str) -> bool:
    return any(module == o or module.startswith(o + ".") for o in ORCHESTRATION)


def code_closure(roots: list[str]) -> dict[str, str]:
    """Every finguard module reachable through imports from ``roots``, with the SHA-256 of its source.

    Orchestration modules (the stage runners, this module, the baseline and MLOps tooling) are not
    followed unless they are roots themselves: DVC already depends on them, and a change to how
    stages are run does not change what a stage computes."""
    seen: dict[str, str] = {}
    todo = list(roots)
    while todo:
        m = todo.pop()
        if _orchestration(m) and m not in roots:
            continue
        f = _module_file(m)
        if f is None or _rel(f) in seen:
            continue
        seen[_rel(f)] = sha256(f)
        todo.extend(_imports(f, m))
        todo.extend(".".join(m.split(".")[:i]) for i in range(1, m.count(".") + 1))   # parent packages run too
    return dict(sorted(seen.items()))


# --------------------------------------------------------------------------- baseline manifest
def protected_files() -> dict[str, str]:
    """Path -> SHA-256 of the files in the baseline manifest ({} when there is no manifest)."""
    from finguard import baseline
    if not baseline.MANIFEST.exists():
        return {}
    m = json.loads(baseline.MANIFEST.read_text(encoding="utf-8"))
    return {p: v["sha256"] for p, v in m.get("files", {}).items()}


# --------------------------------------------------------------------------- status and record
def output_hashes(stage: Stage) -> dict[str, str]:
    return {name: sha256(Path(stage.directory) / name) for name in stage.outputs}


def environment() -> dict:
    from importlib import metadata
    vers = {}
    for p in MODEL_PACKAGES:
        try:
            vers[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            vers[p] = None
    return {"python": sys.version.split()[0], "platform": platform.platform(), "packages": vers}


def expected(stage: Stage) -> dict:
    """The parts of a fingerprint that decide whether the stage reruns."""
    return {"config": stage.config, "config_sha256": digest(stage.config),
            "upstream": upstream_hashes(stage.upstream), "code": code_closure(stage.code)}


def load(stage: Stage) -> dict | None:
    try:
        return json.loads(stage.path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _diff(a: dict, b: dict) -> list[str]:
    keys = sorted(set(a) | set(b))
    return [k for k in keys if a.get(k) != b.get(k)]


def reproducing() -> bool:
    return os.environ.get("FINGUARD_REPRODUCE", "").strip().lower() in ("1", "true", "yes")


def status(stage: Stage, force: bool = False) -> tuple[bool, str]:
    """(skip, reason). Raises StageBlocked when a rerun would overwrite protected baseline files."""
    if force:
        return False, "forced"
    issues = SO.problems(stage.directory, stage.outputs)
    prot = protected_files()
    outs = {_rel(Path(stage.directory) / n): n for n in stage.outputs}
    kept = [p for p in outs if p in prot and outs[p] in stage.preserve]
    for p in kept:                                    # never overwritten, but must still be the baseline file
        f = Path(stage.directory) / outs[p]
        if f.exists() and sha256(f) != prot[p]:
            raise StageBlocked(f"{stage.name}: {p} differs from the baseline manifest; restore it (tools/restore_baseline.py)")
    protected = {p: prot[p] for p in outs if p in prot and outs[p] not in stage.preserve}
    missing = [p for p in protected if not (Path(stage.directory) / outs[p]).exists()]
    if missing and reproducing():
        return False, f"reproduction mode: rebuilding baseline outputs missing here ({', '.join(missing)})"

    def blocked(why: str) -> StageBlocked:
        return StageBlocked(
            f"{stage.name}: {why}, but {', '.join(sorted(protected))} "
            f"{'is a protected baseline file' if len(protected) == 1 else 'are protected baseline files'} "
            f"(reports/audit/baseline_manifest.json). Run the new configuration as an experiment with its own "
            f"run ID, restore the file (tools/restore_baseline.py), or pass --force to overwrite it deliberately.")

    if issues:
        if protected:
            hint = " (restore with `dvc checkout` or tools/restore_baseline.py; on a clean clone set FINGUARD_REPRODUCE=1)" if missing else ""
            raise blocked(f"outputs incomplete ({'; '.join(issues)}){hint}")
        return False, f"incomplete ({'; '.join(issues)})"
    fp = load(stage)
    now = output_hashes(stage)
    if fp is None:
        if protected:
            changed = [p for p, h in protected.items() if now[outs[p]] != h]
            if changed:
                raise blocked(f"{', '.join(changed)} differs from the baseline manifest")
            return True, "baseline outputs, identical to the manifest (no fingerprint yet: --adopt records one)"
        return False, "no fingerprint recorded"
    changed = [n for n in stage.outputs if fp.get("outputs", {}).get(n) != now[n]]
    if changed:
        if protected:
            raise blocked(f"{', '.join(changed)} changed since the fingerprint was recorded")
        return False, f"output changed since recorded: {', '.join(changed)}"
    exp = expected(stage)
    reasons = []
    if fp.get("config_sha256") != exp["config_sha256"]:
        reasons.append("configuration changed (" + ", ".join(_diff(fp.get("config", {}), exp["config"])) + ")")
    up = _diff(fp.get("upstream", {}), exp["upstream"])
    if up:
        reasons.append("upstream changed (" + ", ".join(up[:4]) + (" ..." if len(up) > 4 else "") + ")")
    code = _diff(fp.get("code", {}), exp["code"])
    if code:
        reasons.append("code changed (" + ", ".join(code[:4]) + (" ..." if len(code) > 4 else "") + ")")
    if reasons:
        if protected:
            raise blocked("; ".join(reasons))
        return False, "; ".join(reasons)
    return True, f"up to date (run {fp.get('run_id', '?')})"


def new_run_id(name: str) -> str:
    return f"{name}-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"


def record(stage: Stage, run_id: str | None = None, adopted: bool = False, extra: dict | None = None) -> dict:
    """Write the fingerprint after the stage has written all its outputs."""
    issues = SO.problems(stage.directory, stage.outputs)
    if issues:
        raise RuntimeError(f"{stage.name}: cannot record a fingerprint, outputs incomplete ({'; '.join(issues)})")
    fp = {"schema": SCHEMA, "stage": stage.name, "run_id": run_id or new_run_id(stage.name),
          "created": time.strftime("%Y-%m-%d %H:%M:%S"), "adopted": adopted,
          "directory": _rel(stage.directory), "outputs": output_hashes(stage), **expected(stage),
          "environment": environment()}
    if extra:
        fp["extra"] = extra
    FINGERPRINT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = stage.path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(fp, indent=1, sort_keys=False, default=str), encoding="utf-8")
    tmp.replace(stage.path)
    return fp


def adopt(stage: Stage) -> tuple[bool, str]:
    """Record a fingerprint for outputs that already exist, without rerunning the stage.

    Allowed when the outputs are complete and, if they are protected, identical to the baseline
    manifest. Adopting says: these outputs came from the current configuration, inputs and code."""
    issues = SO.problems(stage.directory, stage.outputs)
    if issues:
        return False, f"not adopted: incomplete ({'; '.join(issues)})"
    prot = protected_files()
    now = output_hashes(stage)
    bad = [n for n in stage.outputs if _rel(Path(stage.directory) / n) in prot and prot[_rel(Path(stage.directory) / n)] != now[n]]
    if bad:
        return False, f"not adopted: {', '.join(bad)} differs from the baseline manifest"
    fp = record(stage, adopted=True)
    return True, f"adopted ({fp['run_id']})"
