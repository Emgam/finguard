"""Pinned retrieval configuration (``corpus/retrieval_pins.json``).

Dense retrieval and cross-encoder re-ranking depend on more than the corpus: the model weights (a
Hugging Face repository changes when its owner pushes), the tokenizer, and the versions of
``sentence-transformers``, ``transformers``, ``tokenizers``, ``torch`` and ``huggingface-hub``. The
pins file records all of them, with the chunker settings, so an evaluation names exactly what it
measured:

    {"models":   {"intfloat/multilingual-e5-small": {"revision": "<commit sha>", ...}, ...},
     "serving":  {"embedder": "...", "reranker": "..."},          # what `build --embedder pinned` uses
     "packages": {"sentence-transformers": "x.y.z", ...},
     "chunker":  {"version": "v2", "target": 400, ...}}

``python -m finguard.rag pin`` fills it where huggingface.co is reachable (the commit each model's
``main`` branch points to, or the revision already in the local cache when offline) and records the
installed package versions. Models are then loaded at that commit (``revision=``), never at whatever
``main`` is on the day.

Checks (``check``): a model with no pinned revision, or an installed package whose version differs from
the pin, is reported. ``FINGUARD_REQUIRE_PINS=1`` (or ``evaluate --require-pins``) turns those reports
into errors, which is how the frozen runs are made. The LSA embedder and the lexical re-ranker have no
weights to pin; they depend on scikit-learn, which the main lock already pins.
"""
from __future__ import annotations

import json
import os
import time
from importlib import metadata
from pathlib import Path

from finguard import config

PINS = Path(config.ROOT / "corpus" / "retrieval_pins.json")
PACKAGES = ("sentence-transformers", "transformers", "tokenizers", "torch", "huggingface-hub", "scikit-learn")
DEFAULT_EMBEDDER = "intfloat/multilingual-e5-small"
DEFAULT_RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
LOCAL = ("lsa", "lexical", "auto", "pinned")                # names that are not Hugging Face models


class PinError(RuntimeError):
    pass


def load(path: Path = PINS) -> dict:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"models": {}, "packages": {}, "serving": {}}


def strict() -> bool:
    return os.environ.get("FINGUARD_REQUIRE_PINS", "") not in ("", "0", "false", "no")


def is_model(name: str | None) -> bool:
    return bool(name) and name not in LOCAL and not name.startswith("lsa") and not name.startswith("lexical")


def revision(name: str, path: Path = PINS) -> str | None:
    """The pinned commit of a Hugging Face model, or None."""
    return (load(path).get("models", {}).get(name) or {}).get("revision")


def resolve_revision(name: str, path: Path = PINS) -> str | None:
    """The revision to load a model at. Under ``FINGUARD_REQUIRE_PINS`` an unpinned model is an error."""
    rev = revision(name, path)
    if rev is None and strict():
        raise PinError(f"{name} has no pinned revision in {Path(path).name}: run `python -m finguard.rag pin` "
                       "where huggingface.co is reachable, or unset FINGUARD_REQUIRE_PINS")
    return rev


def serving(kind: str, path: Path = PINS) -> str:
    """The embedder or re-ranker named in the pins file for the served index ('lsa' / 'lexical' if none)."""
    default = {"embedder": "lsa", "reranker": "lexical"}[kind]
    return load(path).get("serving", {}).get(kind) or default


def installed(packages=PACKAGES) -> dict:
    out = {}
    for p in packages:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def check(models: list[str] | tuple = (), path: Path = PINS) -> list[str]:
    """Problems that make a run unpinned: models without a revision, package versions that differ from the
    pins (only the packages a model needs are compared when no Hugging Face model is used)."""
    pins = load(path)
    problems = []
    hf = [m for m in models if is_model(m)]
    for m in hf:
        if not (pins.get("models", {}).get(m) or {}).get("revision"):
            problems.append(f"model {m}: no pinned revision")
    want = pins.get("packages", {})
    have = installed()
    relevant = PACKAGES if hf else ("scikit-learn",)
    for p in relevant:
        if p in want and want[p] and have.get(p) != want[p]:
            problems.append(f"package {p}: installed {have.get(p)}, pinned {want[p]}")
        elif hf and p != "scikit-learn" and not want.get(p):
            problems.append(f"package {p}: not pinned")
    return problems


def status(models: list[str] | tuple = (), path: Path = PINS) -> dict:
    """What a run records: each model with its revision, the installed packages, and the open problems."""
    pins = load(path)
    return {"models": {m: {"revision": (pins.get("models", {}).get(m) or {}).get("revision") if is_model(m) else None,
                           "kind": "huggingface" if is_model(m) else "local (no weights)"} for m in models if m},
            "packages": installed(), "problems": check(models, path), "pins_file": Path(path).name,
            "pins_sha256": _sha(path)}


def _sha(path: Path) -> str | None:
    import hashlib
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def hub_revision(name: str) -> tuple[str, str]:
    """(commit sha, where it came from) for a model: the Hub's current ``main`` when reachable, else the
    newest revision in the local Hugging Face cache."""
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise PinError("huggingface-hub is not installed: pip install -e .[kb]") from exc
    try:
        info = HfApi().model_info(name)
        if info.sha:
            return info.sha, "huggingface.co"
    except Exception as exc:                                     # offline: fall back to the cache
        hub_error = exc
    else:
        hub_error = None
    from huggingface_hub import scan_cache_dir
    try:
        repos = [r for r in scan_cache_dir().repos if r.repo_id == name and r.repo_type == "model"]
    except Exception:
        repos = []
    revs = sorted((rv for r in repos for rv in r.revisions), key=lambda rv: rv.last_modified, reverse=True)
    if revs:
        return revs[0].commit_hash, "local cache"
    raise PinError(f"cannot resolve a revision for {name}: {hub_error}")


def pin(embedder: str = DEFAULT_EMBEDDER, reranker: str = DEFAULT_RERANKER, serve: bool = True,
        path: Path = PINS, resolver=hub_revision) -> dict:
    """Record the revision of each model, the installed package versions and the chunker settings."""
    from finguard.rag import chunk as C
    pins = load(path)
    pins.setdefault("models", {})
    for name in (embedder, reranker):
        if is_model(name):
            sha, source = resolver(name)
            pins["models"][name] = {"revision": sha, "resolved_from": source, "pinned_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    pins["packages"] = installed()
    pins["chunker"] = {"version": C.DEFAULT_VERSION, "target": C.TARGET, "max_tokens": C.MAX_TOKENS,
                       "min_tokens": C.MIN_TOKENS, "overlap": C.OVERLAP, "merge_below": C.MERGE_BELOW}
    if serve:
        pins["serving"] = {"embedder": embedder, "reranker": reranker}
    pins["schema"] = 1
    Path(path).write_text(json.dumps(pins, indent=1) + "\n", encoding="utf-8")
    return pins
