"""Command line for the knowledge base.

    python -m finguard.rag register FILE --doc-id ID     # copy a downloaded document in, record its SHA-256
    python -m finguard.rag register-dir FOLDER            # copy in every file whose SHA-256 matches the registry
    python -m finguard.rag rehash DOC_ID [DOC_ID ...]     # record a new SHA-256 after editing a project document
    python -m finguard.rag build [--chunker v1|v2] [--embedder lsa|pinned|MODEL] [--index-dir DIR]
                                                          # parse, chunk, index (default: v2 -> data/corpus/index_v2/)
    python -m finguard.rag freeze [--questions v1|v2] [--note TEXT]   # freeze a question set before evaluating
    python -m finguard.rag evaluate [--questions v2] [--index-dir DIR] [--reranker lexical|pinned|MODEL]
                                    [--require-pins] [--note TEXT]
                                                          # four variants, abstention -> reports/retrieval/<run_id>/
    python -m finguard.rag evaluate --questions v1 --index-dir data/corpus/index --legacy-tables reports/tables
                                                          # the Phase 3 tables (frozen DVC stage knowledge_base)
    python -m finguard.rag verify-phase3                  # rebuild the Phase 3 index in a temporary folder and
                                                          # compare its evaluation with reports/tables (writes nothing)
    python -m finguard.rag pin [--embedder MODEL] [--reranker MODEL]  # record model revisions + package versions
    python -m finguard.rag pins                           # show the pins and what differs in this environment
    python -m finguard.rag serve --index-dir DIR          # serve an evaluated index to the policy_search tool
    python -m finguard.rag compare RUN_A RUN_B [--variant V]   # paired bootstrap of B minus A on shared questions
    python -m finguard.rag answer-eval --run RUN_ID [--llm groq] [--split test]
                                                          # answer faithfulness and citations with an LLM
    python -m finguard.rag search "QUERY" [--tier 1] [--jurisdiction EU] [--variant V] [--full]
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

from finguard.rag import corpus, evaluate as ev, pins
from finguard.rag.retrieve import VARIANTS


def cmd_register(a) -> None:
    reg = json.loads(corpus.REGISTRY.read_text(encoding="utf-8"))
    entry = next((e for e in reg["documents"] if e["doc_id"] == a.doc_id), None)
    if entry is None:
        raise SystemExit(f"unknown doc_id {a.doc_id}; add it to corpus/registry.json first")
    src = Path(a.file)
    dest = corpus.locate(entry)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() != dest.resolve():
        shutil.copyfile(src, dest)
    entry["sha256"] = corpus.sha256(dest)
    entry["retrieved"] = entry.get("retrieved") or time.strftime("%Y-%m-%d")
    corpus.REGISTRY.write_text(json.dumps(reg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"registered {a.doc_id}: {dest} sha256={entry['sha256'][:16]}...")


def cmd_register_dir(a) -> None:
    out = corpus.register_dir(Path(a.folder))
    for doc_id, name in out["placed"].items():
        print(f"  {doc_id:<32} <- {name}")
    print(f"placed {len(out['placed'])} document(s); still missing: {out['missing'] or 'none'}")


def cmd_rehash(a) -> None:
    for doc_id in a.doc_ids:
        print(f"{doc_id}: sha256 {corpus.record_hash(doc_id)[:16]}... recorded")


def _index_dir(a, chunker: str | None = None) -> Path:
    if a.index_dir:
        return Path(a.index_dir)
    return corpus.INDEX_DIR if (chunker or "v2") == "v1" else corpus.INDEX_V2_DIR


def _require_pins(a) -> None:
    if getattr(a, "require_pins", False):
        import os
        os.environ["FINGUARD_REQUIRE_PINS"] = "1"


def cmd_build(a) -> None:
    from finguard.rag.index import make_embedder
    _require_pins(a)
    chunker = corpus.chunker_version(a.chunker)
    out = _index_dir(a, chunker)
    index, report = corpus.build(index_dir=out, embedder=make_embedder(a.embedder) if a.embedder else None, chunker=chunker)
    print(f"index written to {out}")
    print(json.dumps({k: v for k, v in report.items() if k != "documents"}, indent=1))
    for d in report["documents"]:
        print(f"  {d['doc_id']:<36} pages={d['pages']} headings={d['headings']} tables={d['tables']} chunks={d['chunks']}")


def cmd_freeze(a) -> None:
    path, frozen = ev.QUESTION_SETS[a.questions]
    if Path(frozen).exists() and not a.refreeze:
        raise SystemExit(f"{Path(frozen).name} exists: the {a.questions} set is already frozen (re-freeze deliberately with --refreeze)")
    print(json.dumps(ev.freeze(path, frozen, note=a.note), indent=1))


def cmd_evaluate(a) -> None:
    from finguard.rag.retrieve import make_reranker
    _require_pins(a)
    path, frozen_file = ev.QUESTION_SETS[a.questions]
    frozen = ev.freeze(path, frozen_file, note="re-frozen at evaluation") if a.refreeze else ev.check_frozen(path, frozen_file)
    index_dir = Path(a.index_dir) if a.index_dir else (corpus.INDEX_DIR if a.legacy_tables else corpus.INDEX_V2_DIR)
    index = corpus.load_index(index_dir)
    reranker = make_reranker(a.reranker)
    questions = ev.load_questions(path)
    res = ev.evaluate(index, questions, variants=a.variants, reranker=reranker)
    from finguard.mlops import tracking                 # MLflow run when installed; never fails the evaluation
    run_id = None
    if a.legacy_tables:                                 # the Phase 3 tables: same files, same columns as delivered
        payload = ev.write_report(res, index, frozen, out_dir=Path(a.legacy_tables))
        if a.note:
            ev.log_run(payload, a.note, path=Path(a.legacy_tables) / "phase3_retrieval_runs.json")
        tracking.log_retrieval(payload, note=a.note)
        abstention = payload["abstention"]
    else:
        status = pins.status([index.embedder.name, getattr(reranker, "name", "lexical")])
        if pins.strict() and status["problems"]:
            raise SystemExit("unpinned run refused (FINGUARD_REQUIRE_PINS): " + "; ".join(status["problems"]))
        payload = ev.write_run(res, index, frozen, a.questions, questions, reranker, out_root=Path(a.out), note=a.note,
                               pin_status=status, index_dir=index_dir)
        run_id = payload["run_id"]
        tracking.log_retrieval({"index_version": index.version, "embedder": index.embedder.name,
                                "chosen_variant": res["chosen_variant"], "abstention": res["abstention"],
                                "questions": frozen, "summary": payload["summary"], "by_split": payload["by_split"]},
                               note=a.note or run_id, source_hash="ret:" + run_id, run_name=run_id)
        abstention = res["abstention"]
    cfg = json.dumps(abstention | {"chosen_variant": res["chosen_variant"], "run_id": run_id,
                                   "reranker_revision": getattr(reranker, "revision", None), "question_set": a.questions},
                     indent=1)
    if run_id:
        (Path(a.out) / run_id / "abstention.json").write_text(cfg, encoding="utf-8")
    phase3 = index_dir.resolve() == corpus.INDEX_DIR.resolve()
    if a.legacy_tables or not phase3:                   # the frozen Phase 3 index keeps its own threshold
        (index_dir / "abstention.json").write_text(cfg, encoding="utf-8")
    else:
        print("note: the Phase 3 index keeps its abstention.json; this run's threshold is in the run directory")
    show = ["variant", "hit_at_1", "hit_at_5", "mrr_at_10", "precision_at_5", "recall_at_5", "citation_at_1", "gold_label_at_5"]
    summary = ev.extended_summary(res["details"], ["variant"])
    print(summary[[c for c in show if c in summary]].round(3).to_string(index=False))
    print("chosen variant (development half):", res["chosen_variant"])
    t = res["abstention"]["test"]
    print(f"abstention (test): {t['correct_abstentions']}/{t['unanswerable']} unanswerable refused, "
          f"{t['false_abstentions']}/{t['answerable']} answerable wrongly refused")
    if run_id:
        la = payload["label_accuracy"]
        print(f"label accuracy: {la['accuracy']:.3f} ({la['correct']}/{la['gold_quotes']} gold quotes); "
              f"all chunks holding a gold quote: {la['chunk_accuracy']:.3f} ({la['chunks_correct']}/{la['chunks_checked']})")
        print("run written to", Path(a.out) / run_id)
        if payload["pins"]["problems"]:
            print("NOTE: unpinned run:", "; ".join(payload["pins"]["problems"]))
    if res["unmapped_gold"]:
        print("WARNING: gold quotes not found in any chunk:", res["unmapped_gold"])


def cmd_verify_phase3(a) -> None:
    """Rebuild the Phase 3 index (chunker v1, LSA, lexical re-ranker) in a temporary folder, evaluate the
    frozen v1 questions and compare with the committed tables. Nothing in the project is written."""
    import pandas as pd
    from finguard import config
    from finguard.rag.index import LsaEmbedder
    from finguard.rag.retrieve import make_reranker
    ev.check_frozen(ev.QUESTIONS, ev.FROZEN)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        index, _ = corpus.build(index_dir=tmp / "index", embedder=LsaEmbedder(), chunker="v1")
        res = ev.evaluate(index, ev.load_questions(ev.QUESTIONS), reranker=make_reranker("lexical"))
        ev.write_report(res, index, ev.check_frozen(), out_dir=tmp)
        ok = True
        for name in ("phase3_retrieval_summary.csv", "phase3_retrieval_details.csv"):
            new, old = pd.read_csv(tmp / name), pd.read_csv(config.TABLE_DIR / name)
            same = new.shape == old.shape and new.round(9).equals(old.round(9))
            ok &= same
            print(f"{name}: {'identical' if same else 'DIFFERENT'}")
        old = json.loads((config.TABLE_DIR / "phase3_retrieval_results.json").read_text(encoding="utf-8"))
        new = json.loads((tmp / "phase3_retrieval_results.json").read_text(encoding="utf-8"))
        for key in ("index_version", "embedder", "chosen_variant", "summary", "by_split"):
            same = json.dumps(old.get(key), sort_keys=True, default=float) == json.dumps(new.get(key), sort_keys=True, default=float)
            ok &= same
            print(f"phase3_retrieval_results.json {key}: {'identical' if same else 'DIFFERENT'}")
        a_old, a_new = old["abstention"], new["abstention"]
        # the threshold is a re-ranker score: compared to 1e-9 (the last digits move with the BLAS library)
        same = (abs(a_old["threshold"] - a_new["threshold"]) < 1e-9
                and all(a_old.get(k) == a_new.get(k) for k in ("grounding_check", "dev", "test", "all")))
        ok &= same
        print(f"phase3_retrieval_results.json abstention: {'identical' if same else 'DIFFERENT'}")
    print("PHASE 3 REPRODUCED" if ok else "PHASE 3 NOT REPRODUCED")
    if not ok:
        raise SystemExit(1)


def cmd_pin(a) -> None:
    rec = pins.pin(a.embedder, a.reranker, serve=not a.no_serve)
    print(json.dumps({k: rec[k] for k in ("models", "serving", "packages")}, indent=1))
    print(f"written {pins.PINS}")


def cmd_pins(a) -> None:
    cur = pins.load()
    used = [cur.get("serving", {}).get("embedder") or "lsa", cur.get("serving", {}).get("reranker") or "lexical"]
    print(json.dumps(cur, indent=1))
    problems = pins.check(used)
    print("problems:", problems or "none")


def cmd_serve(a) -> None:
    print(json.dumps(corpus.set_serving_index(Path(a.index_dir), note=a.note), indent=1))


def cmd_compare(a) -> None:
    out = ev.compare_runs(a.run_a, a.run_b, variant=a.variant)
    print(f"{out['run_b']} ({out['variant_b']}) minus {out['run_a']} ({out['variant_a']}), {out['questions']} questions:")
    for k, m in out["metrics"].items():
        print(f"  {k:<14} {m['a']:.3f} -> {m['b']:.3f}  diff {m['difference']:+.3f}  95% CI [{m['ci95'][0]:+.3f}, {m['ci95'][1]:+.3f}]"
              f"  better/worse {m['b_better']}/{m['a_better']} (n={m['n']})")


def cmd_answer_eval(a) -> None:
    from finguard.rag import answer
    out = answer.evaluate_run(a.run, llm=a.llm, split=a.split, limit=a.limit)
    print(json.dumps({k: v for k, v in out.items() if k != "per_question"}, indent=1, default=float))


def cmd_search(a) -> None:
    from finguard.rag.tool import deployed
    retriever, variant = deployed()
    out = retriever.search(a.query, k=a.k, variant=a.variant or variant, tier=a.tier, jurisdiction=a.jurisdiction)
    if not a.full:
        for p in out.get("passages", []):
            p["text"] = p["text"][:400] + ("..." if len(p["text"]) > 400 else "")
    print(json.dumps(out, indent=1, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register"); r.add_argument("file"); r.add_argument("--doc-id", required=True); r.set_defaults(fn=cmd_register)
    rd = sub.add_parser("register-dir"); rd.add_argument("folder"); rd.set_defaults(fn=cmd_register_dir)
    h = sub.add_parser("rehash"); h.add_argument("doc_ids", nargs="+"); h.set_defaults(fn=cmd_rehash)
    b = sub.add_parser("build"); b.add_argument("--embedder", default=None, help="lsa, pinned (corpus/retrieval_pins.json) or a model")
    b.add_argument("--chunker", choices=("v1", "v2"), default=None, help="default v2 (FINGUARD_CHUNKER)")
    b.add_argument("--index-dir", default=None, help="default data/corpus/index_v2 (v2) or data/corpus/index (v1)")
    b.add_argument("--require-pins", action="store_true"); b.set_defaults(fn=cmd_build)
    f = sub.add_parser("freeze"); f.add_argument("--note", default=""); f.add_argument("--questions", choices=tuple(ev.QUESTION_SETS), default="v2")
    f.add_argument("--refreeze", action="store_true"); f.set_defaults(fn=cmd_freeze)
    e = sub.add_parser("evaluate"); e.add_argument("--variants", nargs="+", default=list(VARIANTS)); e.add_argument("--refreeze", action="store_true")
    e.add_argument("--questions", choices=tuple(ev.QUESTION_SETS), default="v2")
    e.add_argument("--index-dir", default=None, help="default data/corpus/index_v2 (data/corpus/index with --legacy-tables)")
    e.add_argument("--reranker", default=None, help="lexical (default, FINGUARD_RERANKER), pinned, or a cross-encoder model")
    e.add_argument("--out", default=str(ev.RETRIEVAL_DIR), help="where run directories are written")
    e.add_argument("--legacy-tables", default=None, metavar="DIR", help="write the Phase 3 tables to DIR instead of a run directory")
    e.add_argument("--require-pins", action="store_true", help="refuse unpinned models or package versions")
    e.add_argument("--note", default="", help="a note stored with the run")
    e.set_defaults(fn=cmd_evaluate)
    vp = sub.add_parser("verify-phase3"); vp.set_defaults(fn=cmd_verify_phase3)
    pn = sub.add_parser("pin"); pn.add_argument("--embedder", default=pins.DEFAULT_EMBEDDER); pn.add_argument("--reranker", default=pins.DEFAULT_RERANKER)
    pn.add_argument("--no-serve", action="store_true", help="record revisions without making them the served models"); pn.set_defaults(fn=cmd_pin)
    ps = sub.add_parser("pins"); ps.set_defaults(fn=cmd_pins)
    sv = sub.add_parser("serve"); sv.add_argument("--index-dir", required=True); sv.add_argument("--note", default=""); sv.set_defaults(fn=cmd_serve)
    cp = sub.add_parser("compare"); cp.add_argument("run_a"); cp.add_argument("run_b"); cp.add_argument("--variant", default=None)
    cp.set_defaults(fn=cmd_compare)
    ae = sub.add_parser("answer-eval"); ae.add_argument("--run", required=True); ae.add_argument("--llm", default=None)
    ae.add_argument("--split", default="test", choices=("dev", "test", "all")); ae.add_argument("--limit", type=int, default=None)
    ae.set_defaults(fn=cmd_answer_eval)
    s = sub.add_parser("search"); s.add_argument("query"); s.add_argument("--tier", type=int); s.add_argument("--jurisdiction")
    s.add_argument("--variant", default=None, choices=VARIANTS); s.add_argument("--k", type=int, default=5)
    s.add_argument("--full", action="store_true", help="print each passage in full (default: first 400 characters)"); s.set_defaults(fn=cmd_search)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
