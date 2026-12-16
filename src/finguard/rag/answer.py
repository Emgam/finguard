"""Grounded answers over the knowledge base and how faithful they are (Phase E).

An LLM answers each question of an evaluation run from the passages the evaluated retriever returns
(the variant, re-ranker, threshold and grounding check of that run). It must reply in JSON:

    {"abstain": false,
     "claims": [{"text": "one sentence of the answer", "source": "S2",
                 "quote": "words copied exactly from S2 that support the sentence"}]}

or ``{"abstain": true, "claims": []}`` when the passages do not answer. Everything is then scored in
code, never by the LLM:

* faithfulness (per answer, then averaged): the share of claims that are supported, a claim being
  supported when its quote is found verbatim (after normalisation) in the passage it cites, and at
  least ``MIN_OVERLAP`` of the claim's content words appear in that passage;
* citation correctness (answerable questions): a supported claim of the answer cites a passage that
  holds a gold quote, and that passage's section label names the expected section;
* abstention: refused when unanswerable (by the retriever or the LLM), answered when answerable.

The scripted test model cannot be used here (it is not an LLM); with no LLM configured the command
stops, and the run's ``results.json`` keeps ``faithfulness: not run``. Results go to new files in the
run directory (``answers_<llm>_<time>.jsonl`` and ``faithfulness_<llm>_<time>.json``); nothing in the
run is overwritten.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from finguard.rag import corpus, evaluate as ev
from finguard.rag.retrieve import Retriever, make_reranker
from finguard.rag.text import normalize_for_match, tokens

MIN_OVERLAP = 0.6
MAX_CLAIMS = 4
PASSAGE_CHARS = 1500

SYSTEM = (
    "You answer questions about payment-fraud, dispute and AML/KYC rules using ONLY the numbered sources "
    "provided. Reply with one JSON object and nothing else: "
    '{"abstain": false, "claims": [{"text": "...", "source": "S1", "quote": "..."}]}. '
    f"Give at most {MAX_CLAIMS} claims. Each claim is one sentence of the answer; 'source' is the label of the "
    "source that supports it; 'quote' is a span of 5 to 40 words copied character for character from that "
    "source. Do not use outside knowledge. If the sources do not answer the question, reply "
    '{"abstain": true, "claims": []}.'
)


def prompt(question: str, passages: list[dict]) -> str:
    parts = [f"Question: {question}", "", "Sources:"]
    for p in passages:
        where = f"{p.get('title') or p['doc_id']} | {p.get('section') or ''} | pages {p.get('pages') or '-'}"
        parts.append(f"[{p['label']}] {where}\n{p['text'][:PASSAGE_CHARS]}")
    return "\n\n".join(parts)


def claim_supported(claim: dict, passages: dict[str, dict]) -> tuple[bool, str]:
    """(supported, reason) for one claim against the passages by label."""
    p = passages.get(str(claim.get("source", "")).strip().strip("[]"))
    if p is None:
        return False, "cites no returned passage"
    text = normalize_for_match(p["text"])
    quote = normalize_for_match(claim.get("quote") or "")
    if len(quote.split()) < 3:
        return False, "no quote"
    if quote not in text:
        return False, "quote not in the cited passage"
    words = [w for w in tokens(claim.get("text") or "") if len(w) > 2]
    if not words:
        return False, "empty claim"
    have = set(tokens(p["text"]))
    overlap = sum(w in have for w in words) / len(words)
    if overlap < MIN_OVERLAP:
        return False, f"claim words not in the passage ({overlap:.2f})"
    return True, "ok"


def score_answer(q: dict, reply: dict, passages: list[dict]) -> dict:
    """Faithfulness, citation correctness and abstention for one question."""
    by_label = {p["label"]: p for p in passages}
    abstained = bool(reply.get("abstain")) or not reply.get("claims")
    claims = [] if abstained else list(reply.get("claims") or [])[:MAX_CLAIMS]
    checks = [claim_supported(c, by_label) for c in claims]
    out = {"id": q["id"], "answerable": q["answerable"], "split": q.get("split"), "abstained": abstained,
           "abstention_correct": abstained != q["answerable"], "claims": len(claims),
           "supported": sum(ok for ok, _ in checks), "reasons": [r for _, r in checks],
           "faithfulness": (sum(ok for ok, _ in checks) / len(checks)) if checks else None, "citation_correct": None}
    if q["answerable"] and not abstained:                    # only the citations of supported claims count
        cited = {str(c.get("source", "")).strip().strip("[]") for c, (ok, _) in zip(claims, checks) if ok}
        good = False
        for g in q.get("gold", []):
            quote = normalize_for_match(g["quote"])
            for lab in cited:
                p = by_label.get(lab)
                if p and p["doc_id"] == g["doc_id"] and quote in normalize_for_match(p["text"]) \
                        and ev.section_matches(p.get("section") or "", g.get("section")):
                    good = True
        out["citation_correct"] = good
    return out


def summarise(rows: list[dict]) -> dict:
    answered = [r for r in rows if not r["abstained"]]
    faith = [r["faithfulness"] for r in answered if r["faithfulness"] is not None]
    cites = [r["citation_correct"] for r in rows if r["citation_correct"] is not None]
    ans = [r for r in rows if r["answerable"]]
    un = [r for r in rows if not r["answerable"]]
    return {"questions": len(rows), "answered": len(answered),
            "faithfulness": sum(faith) / len(faith) if faith else None,
            "claims": sum(r["claims"] for r in answered), "supported_claims": sum(r["supported"] for r in answered),
            "fully_supported_answers": sum(r["faithfulness"] == 1.0 for r in answered),
            "citation_correctness": sum(cites) / len(cites) if cites else None,
            "abstention_accuracy": sum(r["abstention_correct"] for r in rows) / len(rows) if rows else None,
            "answerable_answered": sum(not r["abstained"] for r in ans), "answerable": len(ans),
            "unanswerable_refused": sum(r["abstained"] for r in un), "unanswerable": len(un)}


def answer(question: str, retriever: Retriever, variant: str, llm, k: int = 5) -> tuple[dict, list[dict], dict]:
    """(reply, passages, trace) for one question. The retriever's own refusal is an abstention."""
    from finguard.agents.llm import parse_json
    found = retriever.search(question, k=k, variant=variant)
    if found["status"] != "ok":
        return {"abstain": True, "claims": [], "by": "retriever"}, [], {"retriever": found["status"]}
    passages = found["passages"]
    resp = llm.complete("answer", SYSTEM, prompt(question, passages), {"question": question})
    try:
        reply = parse_json(resp.text)
    except ValueError as exc:
        reply = {"abstain": False, "claims": [], "error": str(exc)}
    reply["by"] = "llm"
    return reply, passages, {"model": resp.model, "seconds": round(resp.seconds, 2)}


def evaluate_run(run_id: str, llm: str | None = None, split: str = "test", limit: int | None = None,
                 out_root: Path = ev.RETRIEVAL_DIR, client=None) -> dict:
    """Answer the questions of an evaluated run with an LLM and score them."""
    d = Path(out_root) / run_id
    res = json.loads((d / "results.json").read_text(encoding="utf-8"))
    qset = res["question_set"]["name"]
    path, frozen = ev.QUESTION_SETS[qset]
    ev.check_frozen(path, frozen)
    questions = [q for q in ev.load_questions(path) if split == "all" or q.get("split") == split][:limit]
    if client is None:
        from finguard.agents.llm import make_llm
        client = make_llm(llm)
        if client is None or getattr(client, "name", "") == "scripted":
            raise SystemExit("answer faithfulness needs an LLM (e.g. --llm groq); the scripted model is not one")
    from finguard import config
    rel = res["index"].get("dir")
    index_dir = (Path(rel) if Path(rel).is_absolute() else Path(config.ROOT) / rel) if rel else corpus.INDEX_V2_DIR
    index = corpus.load_index(index_dir)
    if index.version != res["index"]["version"]:
        raise SystemExit(f"index {index.version} is not the one evaluated in {run_id} ({res['index']['version']})")
    ab = res["abstention"]
    retriever = Retriever(index, reranker=make_reranker(res["reranker"]["name"], res["reranker"]["revision"]),
                          threshold=ab.get("threshold"), check_names=ab.get("grounding_check", True))
    rows, records = [], []
    for q in questions:
        reply, passages, trace = answer(q["question"], retriever, ab["variant"], client)
        row = score_answer(q, reply, passages)
        rows.append(row)
        records.append({"id": q["id"], "question": q["question"], "reply": reply, "trace": trace,
                        "passages": [{k: p[k] for k in ("label", "chunk_id", "doc_id", "section", "pages")} for p in passages],
                        "score": row})
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = re.sub(r"[^a-z0-9]+", "", str(getattr(client, "name", None) or llm or "llm").lower()) or "llm"
    (d / f"answers_{name}_{stamp}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                                                     encoding="utf-8")
    out = {"run_id": run_id, "llm": getattr(client, "model", name), "split": split, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "min_overlap": MIN_OVERLAP, **summarise(rows), "per_question": rows}
    (d / f"faithfulness_{name}_{stamp}.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out
