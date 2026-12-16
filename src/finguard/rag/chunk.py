"""Heading-based chunking (Project Report v3.0, section 7.2).

* Split on headings: a chunk never crosses a top-level (level 1) section.
* 300-500 tokens per chunk (target 400, approximate LLM tokens). A sub-section shorter than
  300 tokens is not emitted alone: the following sub-sections join it, their headings kept
  inline ("Heading. text ..."), until the chunk reaches 300 tokens; a short tail is merged into
  the chunk before it.
* 12% overlap between consecutive chunks of the same section only.
* Tables of at least 120 tokens are chunks of their own (split by rows if longer than 500
  tokens); smaller tables (often a header fragment found by the PDF table detector) are kept
  in the surrounding text.
* The section path is stored with each chunk and prepended to the text that is indexed.

Chunker v2 (``section_aware=True``, the default since Phase E) fixes the section labels:

* a citeable unit (Condition 10.4, Recommendation 12 or "12. Politically exposed persons", an interpretive
  note, Article, Guideline, numbered section, annex) always starts a new chunk: it is never kept inline
  in the chunk of a short preceding section, which in v1 gave its text the preceding section's label;
* leaving a citeable unit ends its chunk too (the text after Recommendation 8 under "D. PREVENTIVE
  MEASURES" is not added to Recommendation 8's chunk);
* short sibling sub-sections still share a chunk, but a chunk never climbs more than one level above
  the section its text began in (a heading that would leave that section's parent starts a new chunk);
* every sentence carries the section path it was read under, and a chunk is labelled with the deepest
  path common to all its text; merged sub-sections are listed in ``subsections``;
* a title repeated lower in the same document ('THE FATF RECOMMENDATIONS' on the cover and again
  before Recommendation 1) is not nested under itself;
* a remainder shorter than MIN_TOKENS joins the previous chunk when both lie in the same citeable unit
  (v1's short-tail rule, kept inside unit boundaries), so a closing "Related Guidance" paragraph is not
  a chunk of its own; a short unit (a one-sentence Recommendation, a short Article) stays separate.

v1 (``section_aware=False``) is the chunker of the delivered Phase 3 index, kept so it stays reproducible.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from finguard.rag.parse import CITEABLE, Block, citeable  # noqa: F401  (re-exported)
from finguard.rag.text import approx_tokens, fold, join_hyphenation

TARGET, MAX_TOKENS, MIN_TOKENS, OVERLAP = 400, 500, 120, 0.12
MERGE_BELOW = 300                    # sub-sections shorter than this absorb the next one
VERSIONS = ("v1", "v2")
DEFAULT_VERSION = "v2"
_SENT = re.compile(r"(?<=[.!?;:])\s+(?=[\"'(«A-ZÀ-Ý0-9•\-])")
@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    section: str
    page_start: int | None
    page_end: int | None
    kind: str
    text: str
    subsections: tuple[str, ...] = ()        # sub-headings kept inline in this chunk (cited with the section)

    def indexed_text(self, title: str) -> str:
        section = self.section
        if section.lower().startswith(title.lower()):                 # a Markdown H1 that repeats the title
            section = section[len(title):].lstrip(" >")
        path = f"{title} > {section}" if section else title
        return f"{path}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def _common_prefix(paths: list[tuple[str, ...]]) -> tuple[str, ...]:
    out: list[str] = []
    for parts in zip(*paths):
        if all(x == parts[0] for x in parts):
            out.append(parts[0])
        else:
            break
    return tuple(out)


def _sentences(text: str, page: int | None) -> list[tuple[str, int | None]]:
    flat = re.sub(r"\s*\n\s*", " ", join_hyphenation(text)).strip()
    out = []
    for s in _SENT.split(flat):
        words = s.split()
        while len(words) > 300:                                   # pathological run-on text
            out.append((" ".join(words[:300]), page))
            words = words[300:]
        if words:
            out.append((" ".join(words), page))
    return out


def _pack(sents: list[tuple[str, int | None]]) -> list[list[tuple[str, int | None]]]:
    """Group consecutive sentences into chunks of TARGET..MAX_TOKENS with OVERLAP between neighbours."""
    return [sents[a:b] for a, b in _pack_spans(sents)]


def _pack_spans(sents: list[tuple[str, int | None]]) -> list[tuple[int, int]]:
    """The (start, end) sentence spans of ``_pack``."""
    tok = [approx_tokens(s) for s, _ in sents]
    spans: list[tuple[int, int]] = []
    i, n = 0, len(sents)
    while i < n:
        j, size = i, 0
        while j < n and (size == 0 or size + tok[j] <= MAX_TOKENS):
            size += tok[j]
            j += 1
            if size >= TARGET:
                break
        spans.append((i, j))
        if j >= n:
            break
        k, o = j, 0                                               # step back for the overlap, but always advance
        while k - 1 > i and o + tok[k - 1] <= OVERLAP * TARGET:
            k -= 1
            o += tok[k]
        i = k
    if len(spans) >= 2:                                           # merge a short tail into the chunk before it
        (a, b), (c, d) = spans[-2], spans[-1]
        new_part = sum(tok[max(b, c):d])
        if new_part < MIN_TOKENS and sum(tok[a:d]) <= MAX_TOKENS * 1.3:
            spans[-2:] = [(a, d)]
    return spans


def chunk_blocks(blocks: list[Block], doc_id: str, section_aware: bool = True) -> list[Chunk]:
    if section_aware:
        return _chunk_blocks_v2(blocks, doc_id)
    return _chunk_blocks_v1(blocks, doc_id)


def _chunk_blocks_v2(blocks: list[Block], doc_id: str) -> list[Chunk]:
    """Chunks that never cross a top-level section or a citeable unit. A non-citeable sub-section shorter
    than MERGE_BELOW keeps the next sub-heading inline ("Heading. text ..."); the chunk is labelled with
    the deepest section path common to all its sentences."""
    chunks: list[Chunk] = []
    path: list[tuple[int, str]] = []
    pending: list[tuple[str, int | None, tuple[str, ...]]] = []
    start: list[list[tuple[int, str]]] = [[]]       # the section path where the pending text began

    def add(text: str, pages: list[int | None], kind: str, sec: str, subs: tuple[str, ...] = ()) -> None:
        pg = [p for p in pages if p is not None]
        chunks.append(Chunk(f"{doc_id}:{len(chunks):04d}", doc_id, sec, min(pg) if pg else None,
                            max(pg) if pg else None, kind, text, subs))

    sentence_paths: dict[int, list[tuple[str, ...]]] = {}     # text chunk -> section path of each sentence

    def label(paths: list[tuple[str, ...]]) -> tuple[str, tuple[str, ...]]:
        common = _common_prefix(paths)
        return " > ".join(common), tuple(dict.fromkeys(p[len(common)] for p in paths if len(p) > len(common)))

    def unit(p: tuple[str, ...]) -> tuple[str, ...] | None:
        """The path down to the deepest citeable heading (the unit a citation names), if any."""
        idx = [i for i, t in enumerate(p) if citeable(t)]
        return p[:idx[-1] + 1] if idx else None

    def tail_merged() -> bool:
        """A remainder shorter than MIN_TOKENS joins the previous chunk when both lie in the same citeable
        unit (e.g. 'What you can do to help prevent this dispute' at the end of Condition 10.4)."""
        last = len(chunks) - 1
        if last not in sentence_paths or sum(approx_tokens(s) for s, _, _ in pending) >= MIN_TOKENS:
            return False
        prev, new_paths = chunks[last], [p for _, _, p in pending]
        u = unit(_common_prefix(sentence_paths[last]))
        if u is None or u != unit(_common_prefix(new_paths)):
            return False
        text = " ".join(s for s, _, _ in pending)
        if approx_tokens(prev.text) + approx_tokens(text) > MAX_TOKENS * 1.3:
            return False
        paths = sentence_paths[last] + new_paths
        pages = [p for p in [prev.page_start, prev.page_end] + [pg for _, pg, _ in pending] if p is not None]
        prev.text = f"{prev.text} {text}"
        prev.section, prev.subsections = label(paths)
        prev.page_start, prev.page_end = (min(pages), max(pages)) if pages else (None, None)
        sentence_paths[last] = paths
        return True

    def flush() -> None:
        if pending and not tail_merged():
            for a, b in _pack_spans([(s, pg) for s, pg, _ in pending]):
                group = pending[a:b]
                paths = [p for _, _, p in group]
                sec, subs = label(paths)
                add(" ".join(s for s, _, _ in group), [pg for _, pg, _ in group], "text", sec, subs)
                sentence_paths[len(chunks) - 1] = paths
        pending.clear()
        start[0] = []

    def push(item: tuple[str, int | None, tuple[str, ...]]) -> None:
        if not pending:
            start[0] = list(path)
        pending.append(item)

    for b in blocks:
        if b.kind == "heading":
            small = sum(approx_tokens(t) for t, _, _ in pending) < MERGE_BELOW
            keep = [x for x in path if x[0] < b.level]
            closes_unit = any(citeable(t) for _, t in path[len(keep):])      # leaving 'Recommendation 8' etc.
            s0 = start[0]
            leaves_parent = len(s0) >= 2 and b.level <= s0[-2][0]          # a chunk climbs at most one level
            inline = (bool(pending) and small and b.level > 1 and not citeable(b.text) and not closes_unit
                      and not leaves_parent)
            if not inline:
                flush()
            repeat = any(fold(t) == fold(b.text) for _, t in keep)          # a title repeated lower down
            path[:] = keep if repeat else keep + [(b.level, b.text)]
            if inline and not repeat:
                push((b.text.rstrip(".:") + ".", b.page, tuple(t for _, t in path)))
        elif b.kind == "text":
            cur = tuple(t for _, t in path)
            for s, pg in _sentences(b.text, b.page):
                push((s, pg, cur))
        elif approx_tokens(b.text) < MIN_TOKENS:                             # small table: keep it in the text
            rows = [r.strip(" |") for r in b.text.split("\n") if r.strip(" |")]
            push(("; ".join(re.sub(r"\s*\|\s*(\|\s*)*", " | ", r) for r in rows) + ".", b.page,
                  tuple(t for _, t in path)))
        else:
            flush()
            sec = " > ".join(t for _, t in path)
            rows, cur_rows = b.text.split("\n"), []
            for r in rows:
                if cur_rows and approx_tokens("\n".join(cur_rows + [r])) > MAX_TOKENS:
                    add("\n".join(cur_rows), [b.page], "table", sec)
                    cur_rows = [rows[0]] if rows[0] != r else []
                cur_rows.append(r)
            if cur_rows:
                add("\n".join(cur_rows), [b.page], "table", sec)
    flush()
    return chunks


def _chunk_blocks_v1(blocks: list[Block], doc_id: str) -> list[Chunk]:
    """Chunker v1 (the delivered Phase 3 index). Chunks never cross a top-level section. A section
    whose text is shorter than MERGE_BELOW is not emitted on its own: the next sub-heading is kept
    inline in the text ("Heading. text ...") and the chunk keeps the path where its text started."""
    chunks: list[Chunk] = []
    path: list[tuple[int, str]] = []
    pending: list[tuple[str, int | None]] = []
    inline: set[str] = set()                 # sentences of `pending` that are sub-headings kept inline
    pending_path = ""

    def section() -> str:
        return " > ".join(t for _, t in path)

    def add(text: str, pages: list[int | None], kind: str, sec: str, subs: tuple[str, ...] = ()) -> None:
        pg = [p for p in pages if p is not None]
        chunks.append(Chunk(f"{doc_id}:{len(chunks):04d}", doc_id, sec, min(pg) if pg else None,
                            max(pg) if pg else None, kind, text, subs))

    def flush() -> None:
        for group in _pack(pending):
            subs = tuple(dict.fromkeys(s[:-1] for s, _ in group if s in inline))
            add(" ".join(s for s, _ in group), [p for _, p in group], "text", pending_path, subs)
        pending.clear()
        inline.clear()

    for b in blocks:
        if b.kind == "heading":
            small = sum(approx_tokens(t) for t, _ in pending) < MERGE_BELOW
            if pending and small and b.level > 1:
                pending.append((b.text.rstrip(".:") + ".", b.page))            # keep the sub-heading inline
                inline.add(pending[-1][0])
            else:
                flush()
            while path and path[-1][0] >= b.level:
                path.pop()
            path.append((b.level, b.text))
        elif b.kind == "text":
            if not pending:
                pending_path = section()
            pending.extend(_sentences(b.text, b.page))
        elif approx_tokens(b.text) < MIN_TOKENS:                             # small table: keep it in the text
            if not pending:
                pending_path = section()
            rows = [r.strip(" |") for r in b.text.split("\n") if r.strip(" |")]
            pending.append(("; ".join(re.sub(r"\s*\|\s*(\|\s*)*", " | ", r) for r in rows) + ".", b.page))
        else:
            flush()
            rows, cur = b.text.split("\n"), []
            for r in rows:
                if cur and approx_tokens("\n".join(cur + [r])) > MAX_TOKENS:
                    add("\n".join(cur), [b.page], "table", section())
                    cur = [rows[0]] if rows[0] != r else []              # repeat the header row
                cur.append(r)
            if cur:
                add("\n".join(cur), [b.page], "table", section())
    flush()
    return chunks
