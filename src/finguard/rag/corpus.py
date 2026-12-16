"""Document registry and corpus build.

The registry (``corpus/registry.json``, versioned in Git) holds one entry per document:
doc_id, title, publisher, url, published date, retrieval date, jurisdiction, tier (1 = card-not-
present fraud and system documents, 2 = AML/KYC obligations, 3 = jurisdiction or internal),
type, authority level, language, file name, SHA-256 and whether the document is fictional.

Files:
* published documents: ``data/corpus/raw/<file>`` (downloaded by hand from ``url``; not in
  Git, tracked by checksum in the registry);
* project documents (glossaries, playbook): ``corpus/docs/<file>`` (in Git).

``build()`` verifies every checksum, parses, chunks and indexes, and writes an index directory
with a manifest naming the index version, the embedder (and its pinned revision), the chunker
and the document hashes, so a retrieval result can always be traced to the exact files it came
from.

Index directories:
* ``data/corpus/index/``    the Phase 3 index (chunker v1, LSA, lexical re-ranker), frozen: its
  evaluation tables in reports/tables/ are part of the baseline;
* ``data/corpus/index_v2/`` the section-aware index (chunker v2), built by the ``knowledge_base_v2``
  stage and evaluated into reports/retrieval/<run_id>/.

Which one the ``policy_search`` tool serves is recorded in ``corpus/serving_index.json``
(``python -m finguard.rag serve``); without that file it is the Phase 3 index.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from finguard import config
from finguard.rag.chunk import chunk_blocks
from finguard.rag.index import KnowledgeIndex
from finguard.rag.parse import parse

CORPUS_DIR = Path(config.ROOT / "corpus")
REGISTRY = CORPUS_DIR / "registry.json"
PROJECT_DOCS = CORPUS_DIR / "docs"
RAW_DIR = Path(config.ROOT / "data" / "corpus" / "raw")
INDEX_DIR = Path(config.ROOT / "data" / "corpus" / "index")
INDEX_V2_DIR = Path(config.ROOT / "data" / "corpus" / "index_v2")
SERVING = CORPUS_DIR / "serving_index.json"
REQUIRED = ["doc_id", "title", "publisher", "url", "published", "jurisdiction", "tier", "type", "authority", "language", "file"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_registry(path: Path = REGISTRY) -> list[dict]:
    entries = json.loads(Path(path).read_text(encoding="utf-8"))["documents"]
    for e in entries:
        missing = [k for k in REQUIRED if k not in e]
        if missing:
            raise ValueError(f"registry entry {e.get('doc_id')} lacks {missing}")
    ids = [e["doc_id"] for e in entries]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate doc_id in the registry")
    return entries


def locate(entry: dict, raw_dir: Path = RAW_DIR, project_dir: Path = PROJECT_DOCS) -> Path:
    base = project_dir if entry.get("source") == "project" else raw_dir
    return base / entry["file"]


def record_hash(doc_id: str, registry: Path = REGISTRY) -> str:
    """Store the current SHA-256 of a document in the registry (after a project document is edited
    or regenerated, or a published one is replaced by a newer version)."""
    reg = json.loads(Path(registry).read_text(encoding="utf-8"))
    entry = next(e for e in reg["documents"] if e["doc_id"] == doc_id)
    entry["sha256"] = sha256(locate(entry))
    Path(registry).write_text(json.dumps(reg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return entry["sha256"]


def register_dir(src_dir: Path, registry: Path = REGISTRY, raw_dir: Path = RAW_DIR) -> dict:
    """Copy every file in ``src_dir`` whose SHA-256 matches a registered published document into
    ``raw_dir`` under its registered name. Files keep whatever name they were downloaded with;
    the hash identifies them. Returns what was placed and which registered documents are still missing."""
    import shutil
    entries = [e for e in load_registry(registry) if e.get("source") != "project" and e.get("sha256")]
    by_hash = {e["sha256"]: e for e in entries}
    placed = {}
    for f in sorted(Path(src_dir).expanduser().iterdir()):
        if f.is_file():
            e = by_hash.get(sha256(f))
            if e:
                dest = Path(raw_dir) / e["file"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                if f.resolve() != dest.resolve():
                    shutil.copyfile(f, dest)
                placed[e["doc_id"]] = f.name
    return {"placed": placed, "missing": [e["doc_id"] for e in entries if e["doc_id"] not in placed
                                           and not (Path(raw_dir) / e["file"]).exists()]}


def chunker_version(version: str | None = None) -> str:
    from finguard.rag.chunk import DEFAULT_VERSION, VERSIONS
    v = version or os.environ.get("FINGUARD_CHUNKER") or DEFAULT_VERSION
    if v not in VERSIONS:
        raise ValueError(f"unknown chunker {v!r}; one of {VERSIONS}")
    return v


def build(registry: Path = REGISTRY, raw_dir: Path = RAW_DIR, project_dir: Path = PROJECT_DOCS,
          index_dir: Path = INDEX_DIR, embedder=None, strict_hash: bool = True, chunker: str | None = None) -> tuple[KnowledgeIndex, dict]:
    """Parse, chunk and index every registered document. ``chunker`` v2 (default) is section-aware;
    v1 rebuilds the delivered Phase 3 index exactly (FINGUARD_CHUNKER=v1)."""
    t0 = time.time()
    chunker = chunker_version(chunker)
    aware = chunker != "v1"
    entries = load_registry(registry)
    report = {"documents": [], "missing": [], "hash_mismatch": []}
    chunks: list[dict] = []
    docs: dict[str, dict] = {}
    for e in entries:
        path = locate(e, raw_dir, project_dir)
        if not path.exists():
            report["missing"].append({"doc_id": e["doc_id"], "file": str(path), "url": e["url"]})
            continue
        digest = sha256(path)
        if e.get("sha256") and e["sha256"] != digest:
            report["hash_mismatch"].append({"doc_id": e["doc_id"], "expected": e["sha256"], "found": digest})
            if strict_hash:
                continue
        blocks = parse(path, section_aware=aware)
        cs = chunk_blocks(blocks, e["doc_id"], section_aware=aware)
        for c in cs:
            d = c.to_dict()
            d["indexed_text"] = c.indexed_text(e["title"])
            chunks.append(d)
        docs[e["doc_id"]] = e | {"sha256_found": digest}
        pages = max((b.page or 0 for b in blocks), default=0)
        report["documents"].append({"doc_id": e["doc_id"], "pages": pages or None, "blocks": len(blocks),
                                    "headings": sum(b.kind == "heading" for b in blocks),
                                    "tables": sum(b.kind == "table" for b in blocks), "chunks": len(cs)})
    if not chunks:
        raise RuntimeError("no document could be loaded; see the 'missing' list")
    index = KnowledgeIndex.build(chunks, docs, embedder)
    from finguard.rag import chunk as C
    settings = {"version": chunker, "target": C.TARGET, "max_tokens": C.MAX_TOKENS, "min_tokens": C.MIN_TOKENS,
                "overlap": C.OVERLAP, "merge_below": C.MERGE_BELOW}
    if aware:                                  # v1 manifests stay as delivered in Phase 3
        index.meta = {"chunker": settings}
    index.save(index_dir)
    report |= {"index_version": index.version, "embedder": index.embedder.name, "n_chunks": len(chunks),
               "chunker": settings, "embedder_revision": getattr(index.embedder, "revision", None),
               "seconds": round(time.time() - t0, 1)}
    (Path(index_dir) / "build_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return index, report


def load_index(index_dir: Path = INDEX_DIR, registry: Path = REGISTRY) -> KnowledgeIndex:
    docs = {e["doc_id"]: e for e in load_registry(registry)}
    return KnowledgeIndex.load(index_dir, docs)


def _rel(path: Path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(Path(config.ROOT).resolve()).as_posix()
    except ValueError:
        return str(p)


def serving_index_dir(pointer: Path = SERVING) -> Path:
    """The index the ``policy_search`` tool serves: ``corpus/serving_index.json``, else the Phase 3 index."""
    if Path(pointer).exists():
        rec = json.loads(Path(pointer).read_text(encoding="utf-8"))
        d = Path(rec["index_dir"])
        return d if d.is_absolute() else Path(config.ROOT) / d
    return INDEX_DIR


def set_serving_index(index_dir: Path, pointer: Path = SERVING, note: str = "") -> dict:
    """Serve an evaluated index. Refused unless the index has an ``abstention.json`` written by an
    evaluation of this very index version (the threshold is only valid for the index it was tuned on)."""
    d = Path(index_dir)
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    abst = d / "abstention.json"
    if not abst.exists():
        raise RuntimeError(f"{_rel(d)} has not been evaluated: run `python -m finguard.rag evaluate --index {_rel(d)}` first")
    cfg = json.loads(abst.read_text(encoding="utf-8"))
    if cfg.get("index_version") != manifest["index_version"]:
        raise RuntimeError(f"{_rel(d)} was rebuilt ({manifest['index_version']}) after its evaluation "
                           f"({cfg.get('index_version')}): evaluate it again")
    rec = {"index_dir": _rel(d), "index_version": manifest["index_version"], "embedder": manifest.get("embedder"),
           "embedder_revision": manifest.get("embedder_revision"), "chunker": (manifest.get("chunker") or {}).get("version", "v1"),
           "reranker": cfg.get("reranker"), "reranker_revision": cfg.get("reranker_revision"),
           "variant": cfg.get("variant"), "evaluation_run": cfg.get("run_id"),
           "set_at": time.strftime("%Y-%m-%d %H:%M:%S"), "note": note}
    Path(pointer).write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    return rec
