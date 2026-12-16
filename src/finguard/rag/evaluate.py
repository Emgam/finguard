"""Retrieval evaluation (Project Report v3.0, section 7.3).

Question set: ``corpus/questions.jsonl``, one JSON object per line:

    {"id": "q01", "question": "...", "answerable": true, "split": "dev" | "test",
     "gold": [{"doc_id": "...", "quote": "a short exact span of the gold passage"}]}

The set is frozen before the index is evaluated: ``corpus/questions_frozen.json`` stores its
SHA-256 and date, and evaluation stops if the file changed afterwards (``--refreeze`` records
a new version deliberately). A chunk is a gold hit when it belongs to the gold document and
contains the quote (compared after normalisation), so the gold survives re-chunking.

Metrics, on answerable questions: Hit@1, Hit@5, MRR@10 for each retrieval variant, and
Doc@5 (the gold document among the top 5, a looser check that credits an equivalent passage).
Abstention: the grounding check (names in the question must appear in the returned passages)
plus a confidence threshold tuned on the ``dev`` split (balanced accuracy of answering
answerable questions and abstaining on unanswerable ones), reported on ``test`` and on all
questions; the threshold-only rule is reported too, as an ablation. Exit criteria: Hit@5 >= 0.80; at least 8 of 10 unanswerable questions
answered "not covered by the sources".

Phase E (section-aware chunker) adds, without changing the Phase 3 tables (``write_report`` still writes
exactly their columns, and ``reports/tables/`` is never written by a new run):

* question set v2 (``corpus/questions_v2.jsonl``, frozen in ``questions_v2_frozen.json``): the 60 Phase 3
  questions with the expected section of each gold passage, read from the source documents, plus 14
  section-sensitive questions (``origin: phase-e-sections``); the v1 set stays frozen as it was;
* Precision@5 (share of the top 5 passages that contain a gold quote), Recall@5 and Recall@10 (share of
  the gold quotes found in the top k), alongside Hit@1, Hit@5 and MRR@10;
* citation correctness: ``citation@1``, the top passage is from a gold document and its section label
  names the expected section (the citation an answer built on it would carry), and
  ``gold_label@5``, the first gold passage in the top 5 carries the expected section label (labelling
  alone, given the evidence was retrieved); ``label_accuracy`` checks the chunks that hold the gold
  quotes, independently of ranking;
* abstention accuracy (share of all questions handled correctly: answered when answerable, abstained
  when not) and balanced accuracy, for the rule in force and its ablations;
* each run is written to ``reports/retrieval/<run_id>/`` with its configuration (chunker settings,
  embedder and re-ranker with pinned revisions, package versions, question-set hash) and listed in the
  append-only ``reports/retrieval/runs.json``; an existing run directory is never overwritten.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from finguard import config
from finguard.rag.corpus import CORPUS_DIR
from finguard.rag.index import KnowledgeIndex
from finguard.rag.retrieve import VARIANTS, Retriever
from finguard.rag.text import fold, normalize_for_match

QUESTIONS = CORPUS_DIR / "questions.jsonl"
FROZEN = CORPUS_DIR / "questions_frozen.json"
QUESTIONS_V2 = CORPUS_DIR / "questions_v2.jsonl"
FROZEN_V2 = CORPUS_DIR / "questions_v2_frozen.json"
QUESTION_SETS = {"v1": (QUESTIONS, FROZEN), "v2": (QUESTIONS_V2, FROZEN_V2)}
RETRIEVAL_DIR = Path(config.ROOT / "reports" / "retrieval")
LEGACY_DETAIL_COLUMNS = ["id", "split", "answerable", "variant", "first_gold_rank", "hit@1", "hit@5", "doc@5", "rr@10",
                         "confidence", "ungrounded", "top_doc"]


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(path: Path = QUESTIONS, frozen: Path = FROZEN, note: str = "") -> dict:
    rec = {"sha256": file_hash(path), "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "n_questions": len(load_questions(path)),
           "note": note}
    Path(frozen).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def check_frozen(path: Path = QUESTIONS, frozen: Path = FROZEN) -> dict:
    if not Path(frozen).exists():
        raise RuntimeError("the question set is not frozen: run `python -m finguard.rag freeze` before evaluating")
    rec = json.loads(Path(frozen).read_text(encoding="utf-8"))
    if rec["sha256"] != file_hash(path):
        raise RuntimeError(f"{Path(path).name} changed after it was frozen; re-freeze deliberately with --refreeze")
    return rec


def _norm_label(text: str) -> str:
    t = fold(text or "").replace("\u2010", "-").replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-")
    return re.sub(r"\s+", " ", t).strip()


def section_matches(label: str, expected) -> bool:
    """True when a chunk's section label names the expected section: the expected text (one string or a
    list of acceptable ones) appears in the label, not followed by another digit ('Art. 4' is not 'Art. 43').
    ``None`` expects nothing (documents without sections)."""
    if expected is None:
        return True
    options = expected if isinstance(expected, list) else [expected]
    lab = _norm_label(label)
    return any(re.search(re.escape(_norm_label(e)) + r"(?![0-9])", lab) for e in options)


def gold_items(index: KnowledgeIndex, q: dict) -> list[set[int]]:
    """For each gold quote of a question, the chunks that contain it."""
    if not hasattr(index, "_norm"):
        index._norm = [normalize_for_match(c["text"]) for c in index.chunks]
    out = []
    for g in q.get("gold", []):
        quote = normalize_for_match(g["quote"])
        out.append({i for i, c in enumerate(index.chunks) if c["doc_id"] == g["doc_id"] and quote in index._norm[i]})
    return out


def label_accuracy(index: KnowledgeIndex, questions: list[dict]) -> dict:
    """Whether the passages holding gold quotes carry the right section label, independent of ranking
    (questions whose gold names a ``section``).

    * ``accuracy`` (per gold quote): the first chunk in document order that holds the quote is labelled
      with the expected section; the first occurrence is where the rule is stated (later ones re-quote it,
      e.g. the EBA consultation feedback quoting Guideline 1, and are correctly labelled with their own
      section);
    * ``chunk_accuracy`` (strict): every chunk holding the quote, re-quotations included."""
    items = ok_items = checked = ok = 0
    wrong = []
    for q in questions:
        for g, chunks in zip(q.get("gold", []), gold_items(index, q)):
            if g.get("section") is None or not chunks:
                continue
            first = min(chunks)
            items += 1
            ok_items += section_matches(index.chunks[first]["section"], g["section"])
            for i in sorted(chunks):
                checked += 1
                if section_matches(index.chunks[i]["section"], g["section"]):
                    ok += 1
                else:
                    wrong.append({"id": q["id"], "chunk_id": index.chunks[i]["chunk_id"], "first_occurrence": i == first,
                                  "label": index.chunks[i]["section"], "expected": g["section"]})
    return {"gold_quotes": items, "correct": ok_items, "accuracy": ok_items / items if items else None,
            "chunks_checked": checked, "chunks_correct": ok, "chunk_accuracy": ok / checked if checked else None,
            "wrong": wrong}


def gold_chunks(index: KnowledgeIndex, q: dict) -> set[int]:
    hits = set()
    norm = [normalize_for_match(c["text"]) for c in index.chunks] if not hasattr(index, "_norm") else index._norm
    index._norm = norm
    for g in q.get("gold", []):
        quote = normalize_for_match(g["quote"])
        for i, c in enumerate(index.chunks):
            if c["doc_id"] == g["doc_id"] and quote in norm[i]:
                hits.add(i)
    return hits


def _tune_threshold(conf: np.ndarray, answerable: np.ndarray, flagged: np.ndarray | None = None) -> float:
    """Threshold with the best balanced accuracy; ``flagged`` questions abstain whatever the threshold.
    Ties go to the lowest threshold (fewest false abstentions)."""
    flagged = np.zeros(len(conf), dtype=bool) if flagged is None else np.asarray(flagged, dtype=bool)
    cands = np.unique(np.r_[0.0, conf, conf.max() + 1e-6])
    best, best_t = -1.0, 0.0
    for t in cands:
        answer = (conf >= t) & ~flagged
        ans_ok = answer[answerable].mean() if answerable.any() else 1.0
        abs_ok = (~answer[~answerable]).mean() if (~answerable).any() else 1.0
        score = (ans_ok + abs_ok) / 2
        if score > best + 1e-12:
            best, best_t = score, float(t)
    return best_t


TARGET_HIT5 = 0.80


def choose_variant(by_split: pd.DataFrame, variants=VARIANTS, target: float = TARGET_HIT5) -> str:
    """The simplest variant (in the order bm25, dense, hybrid, hybrid_rerank) whose Hit@5 on the
    development half reaches the target; the best development Hit@5 if none does."""
    dev = by_split[by_split.split == "dev"].set_index("variant").hit_at_5
    ok = [v for v in variants if v in dev.index and dev[v] >= target - 1e-9]
    return ok[0] if ok else str(dev.idxmax())


def evaluate(index: KnowledgeIndex, questions: list[dict], variants=VARIANTS, k: int = 5, abstain_variant: str = "auto",
             reranker=None):
    """``abstain_variant="auto"``: abstention is tuned for the variant chosen on the development half."""
    retr = Retriever(index, reranker=reranker)
    rows = []
    unmapped = []
    for q in questions:
        gold = gold_chunks(index, q) if q["answerable"] else set()
        items = gold_items(index, q) if q["answerable"] else []
        if q["answerable"] and not gold:
            unmapped.append(q["id"])
        gold_docs = {g["doc_id"] for g in q.get("gold", [])}
        has_sections = q["answerable"] and all("section" in g for g in q.get("gold", []))
        for v in variants:
            # ranks are read down to 10 (MRR@10); confidence and grounding use the top k the tool returns
            order, _, conf = retr.rank(q["question"], v, k=10, conf_k=k, **q.get("filters", {}))
            top = [int(i) for i in order]
            ranks = [r for r, i in enumerate(top, 1) if i in gold]
            first = ranks[0] if ranks else None
            docs5 = [index.chunks[i]["doc_id"] for i in top[:k]]
            row = {"id": q["id"], "split": q.get("split", "test"), "answerable": q["answerable"], "variant": v,
                   "first_gold_rank": first, "hit@1": first == 1, "hit@5": first is not None and first <= k,
                   "doc@5": bool(gold_docs & set(docs5)), "rr@10": 1.0 / first if first else 0.0, "confidence": conf,
                   "ungrounded": "|".join(retr.ungrounded(q["question"], top[:k])),
                   "top_doc": docs5[0] if docs5 else None,
                   # Phase E metrics (not written to the Phase 3 tables)
                   "origin": q.get("origin", "phase3"),
                   "p@5": len(gold & set(top[:k])) / k if q["answerable"] else None,
                   "r@5": (sum(bool(s & set(top[:k])) for s in items) / len(items)) if items else None,
                   "r@10": (sum(bool(s & set(top[:10])) for s in items) / len(items)) if items else None,
                   "top_section": index.chunks[top[0]]["section"] if top else None,
                   "citation@1": None, "gold_label@5": None}
            if has_sections and top:
                t0 = index.chunks[top[0]]
                row["citation@1"] = any(t0["doc_id"] == g["doc_id"] and section_matches(t0["section"], g["section"])
                                        for g in q["gold"])
                if first is not None and first <= k:
                    gi = index.chunks[top[first - 1]]
                    row["gold_label@5"] = any(top[first - 1] in s and section_matches(gi["section"], g["section"])
                                              for g, s in zip(q["gold"], items))
            rows.append(row)
    det = pd.DataFrame(rows)
    ans = det[det.answerable]
    summary = ans.groupby("variant").agg(questions=("id", "size"), hit_at_1=("hit@1", "mean"), hit_at_5=("hit@5", "mean"),
                                        doc_at_5=("doc@5", "mean"), mrr_at_10=("rr@10", "mean")).reindex(list(variants))
    summary_by_split = ans.groupby(["variant", "split"]).agg(questions=("id", "size"), hit_at_1=("hit@1", "mean"),
                                                             hit_at_5=("hit@5", "mean"), doc_at_5=("doc@5", "mean"),
                                                             mrr_at_10=("rr@10", "mean")).reset_index()

    chosen_variant = choose_variant(summary_by_split, variants)
    if abstain_variant == "auto":
        abstain_variant = chosen_variant
    a = det[det.variant == abstain_variant].set_index("id")
    a["flagged"] = a.ungrounded.fillna("").str.len() > 0
    dev = a[a.split == "dev"]

    def rule(t: float, use_names: bool) -> dict:
        def part_stats(part: pd.DataFrame) -> dict:
            abstain = (part.confidence < t) | (part.flagged if use_names else False)
            un, an = ~part.answerable, part.answerable
            return {"unanswerable": int(un.sum()), "correct_abstentions": int((abstain & un).sum()),
                    "answerable": int(an.sum()), "false_abstentions": int((abstain & an).sum()),
                    "hit@5_after_abstention": float((~abstain & part["hit@5"])[an].mean()) if an.any() else None}
        return {"threshold": t, "grounding_check": use_names, "dev": part_stats(dev),
                "test": part_stats(a[a.split == "test"]), "all": part_stats(a)}

    # Each check is calibrated on its own: the threshold is tuned on dev without the grounding
    # check, then the two are combined (abstain if either fires). Tuning the threshold jointly
    # with the check lets five dev questions decide both rules; it is kept as an ablation
    # because it was tried (run 3) and over-fitted: dev 5/5, test 2/5.
    t_only = _tune_threshold(dev.confidence.to_numpy(), dev.answerable.to_numpy()) if len(dev) else 0.0
    t_joint = _tune_threshold(dev.confidence.to_numpy(), dev.answerable.to_numpy(), dev.flagged.to_numpy()) if len(dev) else 0.0
    chosen = rule(t_only, True)
    # the threshold is a score of THIS re-ranker on THIS index: both are recorded, and the tool
    # refuses to apply the threshold with another re-ranker or a rebuilt index
    abstention = {"variant": abstain_variant, "tuned_on": "dev", "reranker": getattr(retr.reranker, "name", "lexical"),
                  "embedder": index.embedder.name, "index_version": index.version,
                  "rule": "abstain if a name in the question is in no returned passage, or if confidence < threshold "
                          "(threshold tuned on dev alone)", **chosen,
                  "ablations": {"threshold_only": rule(t_only, False), "grounding_only": rule(0.0, True),
                                "jointly_tuned": rule(t_joint, True)}}
    return {"summary": summary.reset_index(), "by_split": summary_by_split, "details": det, "abstention": abstention,
            "chosen_variant": chosen_variant, "unmapped_gold": unmapped}


METRICS = {"questions": ("id", "size"), "hit_at_1": ("hit@1", "mean"), "hit_at_5": ("hit@5", "mean"),
           "mrr_at_10": ("rr@10", "mean"), "precision_at_5": ("p@5", "mean"), "recall_at_5": ("r@5", "mean"),
           "recall_at_10": ("r@10", "mean"), "doc_at_5": ("doc@5", "mean"), "citation_at_1": ("citation@1", "mean"),
           "gold_label_at_5": ("gold_label@5", "mean")}


def extended_summary(det: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Every retrieval metric on the answerable questions, grouped by ``by`` (citation metrics over the
    questions whose gold names a section; gold_label@5 over those whose gold passage was retrieved)."""
    ans = det[det.answerable].copy()
    for c in ("p@5", "r@5", "r@10", "citation@1", "gold_label@5"):
        ans[c] = pd.to_numeric(ans[c].astype("object").where(ans[c].notna()), errors="coerce")
    return ans.groupby(by).agg(**METRICS).reset_index()


def abstention_accuracy(stats: dict) -> dict:
    """Accuracy and balanced accuracy of one abstention rule on one part (dev / test / all)."""
    un, an = stats["unanswerable"], stats["answerable"]
    right = stats["correct_abstentions"] + (an - stats["false_abstentions"])
    abs_rate = stats["correct_abstentions"] / un if un else None
    ans_rate = (an - stats["false_abstentions"]) / an if an else None
    return {"accuracy": right / (un + an) if un + an else None, "abstention_recall": abs_rate, "answer_rate": ans_rate,
            "balanced_accuracy": (abs_rate + ans_rate) / 2 if abs_rate is not None and ans_rate is not None else None}


def _rel(path: Path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(Path(config.ROOT).resolve()).as_posix()
    except ValueError:
        return str(p)


def _short(name: str | None) -> str:
    n = (name or "none").split("/")[-1].lower()
    return re.sub(r"[^a-z0-9]+", "", n.replace("multilingual", "ml"))[:14] or "none"


def run_id_for(index: KnowledgeIndex, reranker_name: str, qset: str, when: float | None = None) -> str:
    chunker = (index.meta.get("chunker") or {}).get("version", "v1")
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(when or time.time()))
    return f"ret-{stamp}-{chunker}-{_short(index.embedder.name)}-{_short(reranker_name)}-q{qset}"


def write_run(res: dict, index: KnowledgeIndex, frozen: dict, qset: str, questions: list[dict], reranker,
              out_root: Path = RETRIEVAL_DIR, run_id: str | None = None, note: str = "", pin_status: dict | None = None,
              index_dir: Path | None = None) -> dict:
    """One evaluation run in its own directory (never overwritten), listed in ``runs.json``."""
    out_root = Path(out_root)
    run_id = run_id or run_id_for(index, getattr(reranker, "name", "lexical"), qset)
    d = out_root / run_id
    if d.exists():
        raise FileExistsError(f"{d} exists: evaluation runs are never overwritten")
    d.mkdir(parents=True)
    det = res["details"]
    summary = extended_summary(det, ["variant"]).set_index("variant").reindex(list(res["summary"].variant)).reset_index()
    by_split = extended_summary(det, ["variant", "split"])
    by_origin = extended_summary(det, ["variant", "origin"])
    summary.to_csv(d / "summary.csv", index=False)
    by_split.to_csv(d / "by_split.csv", index=False)
    by_origin.to_csv(d / "by_origin.csv", index=False)
    det.to_csv(d / "details.csv", index=False)
    labels = label_accuracy(index, questions)
    abst = res["abstention"]
    abst_acc = {"rule": {part: abstention_accuracy(abst[part]) for part in ("dev", "test", "all")},
                "ablations": {name: {part: abstention_accuracy(r[part]) for part in ("dev", "test", "all")}
                              for name, r in abst.get("ablations", {}).items()}}
    payload = {
        "run_id": run_id, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "note": note,
        "question_set": {"name": qset, **frozen},
        "index": {"version": index.version, "dir": _rel(index_dir) if index_dir else None, "n_chunks": len(index.chunks),
                  "chunker": index.meta.get("chunker") or {"version": "v1"},
                  "embedder": index.embedder.name, "embedder_revision": getattr(index.embedder, "revision", None)},
        "reranker": {"name": getattr(reranker, "name", "lexical"), "revision": getattr(reranker, "revision", None)},
        "pins": pin_status,
        "summary": summary.to_dict("records"), "by_split": by_split.to_dict("records"), "by_origin": by_origin.to_dict("records"),
        "chosen_variant": res["chosen_variant"],
        "selection_rule": f"simplest variant with development-half Hit@5 >= {TARGET_HIT5:.2f}",
        "abstention": abst, "abstention_accuracy": abst_acc,
        "label_accuracy": {k: v for k, v in labels.items() if k != "wrong"}, "label_errors": labels["wrong"],
        "unmapped_gold": res["unmapped_gold"],
        "faithfulness": {"status": "not run", "how": f"python -m finguard.rag answer-eval --run {run_id} --llm groq"},
    }
    (d / "results.json").write_text(json.dumps(payload, indent=1, default=float), encoding="utf-8")
    runs_file = out_root / "runs.json"
    runs = json.loads(runs_file.read_text(encoding="utf-8")) if runs_file.exists() else []
    chosen = next((r for r in payload["summary"] if r["variant"] == res["chosen_variant"]), {})
    runs.append({"run_id": run_id, "at": payload["at"], "note": note, "question_set": qset, "index_version": index.version,
                 "chunker": payload["index"]["chunker"].get("version"), "embedder": index.embedder.name,
                 "embedder_revision": payload["index"]["embedder_revision"], "reranker": payload["reranker"]["name"],
                 "reranker_revision": payload["reranker"]["revision"], "chosen_variant": res["chosen_variant"],
                 "chosen": {k: chosen.get(k) for k in ("hit_at_1", "hit_at_5", "mrr_at_10", "precision_at_5", "recall_at_5",
                                                       "citation_at_1", "gold_label_at_5")},
                 "label_accuracy": labels["accuracy"], "label_chunk_accuracy": labels["chunk_accuracy"],
                 "abstention_test_accuracy": abst_acc["rule"]["test"]["accuracy"],
                 "pins_problems": (pin_status or {}).get("problems")})
    runs_file.write_text(json.dumps(runs, indent=1, default=float), encoding="utf-8")
    return payload


def write_report(res: dict, index: KnowledgeIndex, frozen: dict, out_dir: Path = config.TABLE_DIR) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res["summary"].to_csv(out_dir / "phase3_retrieval_summary.csv", index=False)
    res["details"][LEGACY_DETAIL_COLUMNS].to_csv(out_dir / "phase3_retrieval_details.csv", index=False)
    payload = {"index_version": index.version, "embedder": index.embedder.name, "questions": frozen,
               "summary": res["summary"].to_dict("records"), "by_split": res["by_split"].to_dict("records"),
               "chosen_variant": res["chosen_variant"],
               "selection_rule": f"simplest variant with development-half Hit@5 >= {TARGET_HIT5:.2f}",
               "abstention": res["abstention"], "unmapped_gold": res["unmapped_gold"]}
    (out_dir / "phase3_retrieval_results.json").write_text(json.dumps(payload, indent=1, default=float), encoding="utf-8")
    return payload


RUNS = config.TABLE_DIR / "phase3_retrieval_runs.json"


def log_run(payload: dict, note: str, path: Path = RUNS) -> list[dict]:
    """Append one evaluation run (what changed, overall and per-split results) to the run log, so the
    report can show every evaluation of the frozen question set, not only the last one."""
    runs = json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else []
    runs.append({"run": len(runs) + 1, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "note": note,
                 "index_version": payload["index_version"], "embedder": payload["embedder"],
                 "chosen_variant": payload.get("chosen_variant"), "abstention_variant": payload["abstention"]["variant"],
                 "summary": payload["summary"], "by_split": payload["by_split"],
                 "abstention": {k: payload["abstention"][k] for k in ("threshold", "grounding_check", "dev", "test", "all")},
                 "ablations": {k: {kk: v[kk] for kk in ("threshold", "dev", "test", "all")}
                               for k, v in payload["abstention"].get("ablations", {}).items()}})
    Path(path).write_text(json.dumps(runs, indent=1, default=float), encoding="utf-8")
    return runs


def compare_runs(run_a: str, run_b: str, variant: str | None = None, out_root: Path = RETRIEVAL_DIR,
                 resamples: int = 1000, seed: int = 0, write: bool = True) -> dict:
    """Paired comparison of two runs on the questions they share (B minus A), for one variant (default:
    each run's chosen variant): question-level bootstrap intervals of the difference in Hit@1, Hit@5,
    MRR@10 and citation@1, with the questions won and lost. Written to
    ``reports/retrieval/comparisons/<a>__<b>[__<variant>].json`` (an existing comparison is not overwritten)."""
    root = Path(out_root)
    res = {r: json.loads((root / r / "results.json").read_text(encoding="utf-8")) for r in (run_a, run_b)}
    det = {r: pd.read_csv(root / r / "details.csv") for r in (run_a, run_b)}
    va, vb = (variant or res[run_a]["chosen_variant"]), (variant or res[run_b]["chosen_variant"])
    a = det[run_a][(det[run_a].variant == va) & det[run_a].answerable].set_index("id")
    b = det[run_b][(det[run_b].variant == vb) & det[run_b].answerable].set_index("id")
    ids = sorted(set(a.index) & set(b.index))
    rng = np.random.RandomState(seed)
    out = {"run_a": run_a, "run_b": run_b, "variant_a": va, "variant_b": vb, "questions": len(ids),
           "bootstrap": {"resamples": resamples, "seed": seed, "unit": "question"}, "metrics": {}}
    for name, col in (("hit_at_1", "hit@1"), ("hit_at_5", "hit@5"), ("mrr_at_10", "rr@10"), ("citation_at_1", "citation@1")):
        x = pd.to_numeric(a.loc[ids, col], errors="coerce").astype(float)
        y = pd.to_numeric(b.loc[ids, col], errors="coerce").astype(float)
        keep = x.notna() & y.notna()
        x, y = x[keep].to_numpy(), y[keep].to_numpy()
        if not len(x):
            continue
        d = y - x
        boots = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(resamples)]
        out["metrics"][name] = {"a": float(x.mean()), "b": float(y.mean()), "difference": float(d.mean()),
                                "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                "n": int(len(d)), "b_better": int((d > 0).sum()), "a_better": int((d < 0).sum()),
                                "a_better_ids": [i for i, v in zip(np.array(ids)[keep.to_numpy()], d) if v < 0]}
    if write:
        cdir = root / "comparisons"
        cdir.mkdir(parents=True, exist_ok=True)
        f = cdir / (f"{run_a}__{run_b}" + (f"__{variant}" if variant else "") + ".json")
        if f.exists():
            raise FileExistsError(f"{f} exists")
        f.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out
