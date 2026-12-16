"""Phase E: section labels (Visa 10.4, FATF recommendations and interpretive notes), the v2 evaluation
metrics, retrieval pins, the served-index pointer and answer faithfulness scoring.

Synthetic PDFs reproduce the layouts that broke the Phase 3 labels (generated with reportlab; skipped
when it is not installed). The checks on the real documents run only where data/corpus/raw holds them."""
import json
import tempfile
from pathlib import Path
from unittest import SkipTest

from finguard.rag import corpus, pins
from finguard.rag import evaluate as ev
from finguard.rag.chunk import chunk_blocks
from finguard.rag.index import LsaEmbedder
from finguard.rag.parse import Block, citeable, parse_pdf

FILL = ("The merchant should keep records of the transaction, the customer details, the delivery and any contact "
        "with the cardholder, and should answer the acquirer within the time limit. ")


def _canvas(path: Path):
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
    except ImportError as exc:
        raise SkipTest("reportlab not installed") from exc
    return canvas.Canvas(str(path), pagesize=A4), A4


class _Writer:
    def __init__(self, path: Path):
        self.c, (self.w, self.h) = _canvas(path)
        self.y = self.h - 60

    def line(self, text: str, size: float = 10, bold: bool = False, gap: float = 14):
        if self.y < 70:
            self.page()
        self.c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        self.c.drawString(50, self.y, text)
        self.y -= gap

    def para(self, text: str, size: float = 10):
        words, cur = text.split(), []
        for w in words:
            if self.c.stringWidth(" ".join(cur + [w]), "Helvetica", size) > 480:
                self.line(" ".join(cur), size)
                cur = []
            cur.append(w)
        if cur:
            self.line(" ".join(cur), size)

    def page(self):
        self.c.showPage()
        self.y = self.h - 60

    def save(self):
        self.c.save()


def _visa_pdf(path: Path) -> None:
    """Condition headings at 13 pt, their sub-headings bold at 11 pt, body at 10 pt (the Visa guide's layout)."""
    pdf = _Writer(path)
    pdf.line("Dispute Guide for Merchants", 24, True, 40)
    pdf.line("Fraud Disputes (Category 10)", 16, True, 26)
    pdf.para("Fraud disputes are raised when a cardholder says a transaction was not authorised. " * 3)
    for cond, what in (("Condition 10.3 - Other Fraud - Card-Present Environment", "a card-present transaction that was key-entered"),
                       ("Condition 10.4 - Other Fraud - Card-Absent Environment", "a card-absent transaction such as an online order")):
        pdf.line(cond, 13, True, 22)
        pdf.line("What this dispute is about", 11, True, 18)
        pdf.para(f"This dispute applies to {what}. " + FILL * 2)
        pdf.line("What you can do to help prevent this dispute", 11, True, 18)
        pdf.para(f"Prevention for {what}: verify the cardholder before shipping. " + FILL)
    pdf.save()


def _fatf_pdf(path: Path) -> None:
    """Group titles at 14 pt, recommendation headings and all-caps group headings at 12 pt, body 11 pt, a body
    line that starts with 'Recommendation 10.', the running header repeated as a large title, and an
    interpretive note after the last recommendation."""
    pdf = _Writer(path)
    pdf.line("THE TEST RECOMMENDATIONS", 9, False, 30)
    pdf.line("THE TEST RECOMMENDATIONS", 22, True, 34)
    pdf.line("INTRODUCTION", 16, True, 24)
    pdf.para("The recommendations set out a framework of measures. " * 4, 11)
    pdf.page()
    pdf.line("THE TEST RECOMMENDATIONS", 9, False, 30)
    pdf.line("THE TEST RECOMMENDATIONS", 16, True, 26)
    pdf.line("D. PREVENTIVE MEASURES", 14, True, 22)
    pdf.line("9. Financial institution secrecy laws", 12, True, 18)
    pdf.para("Countries should ensure that financial institution secrecy laws do not inhibit implementation of the recommendations.", 11)
    pdf.line("CUSTOMER DUE DILIGENCE AND RECORD-KEEPING", 12, True, 18)
    pdf.line("10. Customer due diligence *", 12, True, 18)
    pdf.para("Financial institutions should be prohibited from keeping anonymous accounts. " * 3, 11)
    pdf.line("of the CDD measures set out in", 11)
    pdf.line("Recommendation 10.", 11)
    pdf.para("Financial institutions should apply the measures to existing customers on the basis of materiality. " * 2, 11)
    pdf.line("11. Record-keeping", 12, True, 18)
    pdf.para("Financial institutions should be required to maintain, for at least five years, all necessary records on transactions. " * 2, 11)
    pdf.line("ADDITIONAL MEASURES FOR SPECIFIC CUSTOMERS AND ACTIVITIES", 12, True, 18)
    pdf.line("12. Politically exposed persons *", 12, True, 18)
    pdf.para("Financial institutions should obtain senior management approval for business relationships with foreign politically exposed persons. " * 2, 11)
    pdf.page()
    pdf.line("THE TEST RECOMMENDATIONS", 9, False, 30)
    pdf.line("INTERPRETIVE NOTE TO RECOMMENDATION 10 (CUSTOMER DUE DILIGENCE)", 12, True, 20)
    pdf.para("1. If a financial institution suspects money laundering it should make a suspicious transaction report. " * 3, 11)
    pdf.save()


def _labels_of(chunks, phrase: str) -> list[str]:
    return [c.section for c in chunks if phrase in c.text]


def test_visa_condition_text_is_labelled_with_its_own_condition():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "visa.pdf"
        _visa_pdf(path)
        v2 = chunk_blocks(parse_pdf(path), "visa")
        v1 = chunk_blocks(parse_pdf(path, section_aware=False), "visa", section_aware=False)
    for lab in _labels_of(v2, "card-absent transaction such as an online order"):
        assert "Condition 10.4" in lab and "10.3" not in lab, lab
    for lab in _labels_of(v2, "card-present transaction that was key-entered"):
        assert "Condition 10.3" in lab and "10.4" not in lab, lab
    # the Phase 3 chunker is kept as it was: there, 10.4 text sits under the 10.3 prevention section
    assert any("10.4" not in lab for lab in _labels_of(v1, "card-absent transaction such as an online order"))


def test_fatf_recommendations_and_interpretive_notes_keep_their_own_labels():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "fatf.pdf"
        _fatf_pdf(path)
        blocks = parse_pdf(path)
        chunks = chunk_blocks(blocks, "fatf")
    heads = [b.text for b in blocks if b.kind == "heading"]
    assert "Recommendation 10." not in heads                       # a line continuing a sentence is not a heading
    assert "10. Customer due diligence *" in heads and "CUSTOMER DUE DILIGENCE AND RECORD-KEEPING" in heads   # not joined
    expected = {"secrecy laws do not inhibit": "9. Financial institution secrecy laws",
                "prohibited from keeping anonymous accounts": "10. Customer due diligence",
                "at least five years": "11. Record-keeping",
                "foreign politically exposed persons": "12. Politically exposed persons",
                "make a suspicious transaction report": "INTERPRETIVE NOTE TO RECOMMENDATION 10"}
    for phrase, unit in expected.items():
        labels = _labels_of(chunks, phrase)
        assert labels and all(unit in lab for lab in labels), (phrase, labels)
    note = _labels_of(chunks, "make a suspicious transaction report")[0]
    assert "12." not in note and "PREVENTIVE" not in note             # top level, not nested under the last recommendation
    for lab in _labels_of(chunks, "at least five years"):
        assert "INTRODUCTION" not in lab                              # the large repeated title closes the introduction
        assert lab.count("THE TEST RECOMMENDATIONS") <= 1             # and is not nested under itself


def test_chunker_never_carries_a_unit_into_the_next_and_merges_short_tails_inside_a_unit():
    long = " ".join(f"Sentence {i} explains how the merchant answers the dispute with evidence." for i in range(45))
    blocks = [Block("heading", "Guide", 1, 1), Block("heading", "Condition 10.3 - Card present", 1, 2),
              Block("text", long, 1), Block("heading", "Related Guidance", 2, 3),
              Block("text", "See the general guidance on responding.", 2),
              Block("heading", "Condition 10.4 - Card absent", 2, 2), Block("text", "Short text on card-absent fraud.", 2),
              Block("heading", "Recommendation 9", 3, 2), Block("text", "Secrecy laws must not inhibit the rules.", 3)]
    chunks = chunk_blocks(blocks, "g")
    tail = [c for c in chunks if "general guidance on responding" in c.text]
    assert len(tail) == 1 and "Condition 10.3" in tail[0].section and len(tail[0].text) > 200     # merged, same unit
    assert [c.section for c in chunks if "card-absent fraud" in c.text] == ["Guide > Condition 10.4 - Card absent"]
    assert [c.section for c in chunks if "Secrecy laws" in c.text] == ["Guide > Recommendation 9"]  # short units stay apart


def test_citeable_headings():
    for t in ("Condition 10.4 - Other Fraud", "Recommendation 12", "12. Politically exposed persons *", "Art. 43",
              "Article Premier", "Guideline 3: Frequency", "INTERPRETIVE NOTE TO RECOMMENDATION 10", "Annex A: indicators", "4.1 Proxy features"):
        assert citeable(t), t
    for t in ("What this dispute is about", "Related Guidance", "CUSTOMER DUE DILIGENCE AND RECORD-KEEPING", "Executive Summary"):
        assert not citeable(t), t


def test_section_matching_is_exact_on_numbers():
    assert ev.section_matches("Guide > Art. 43", "Art. 43") and not ev.section_matches("Guide > Art. 43", "Art. 4")
    assert ev.section_matches("X > Condition 10.4 — Other Fraud", "Condition 10.4")
    assert not ev.section_matches("X > Condition 10.41", "Condition 10.4")
    assert ev.section_matches("Report > 6. The geographical dimension", ["Executive Summary", "6. The geographical"])
    assert ev.section_matches("", None)


# --------------------------------------------------------------------------- evaluation on a tiny corpus
DOC = """# Rules

## Condition 10.3

Card-present fraud: the card was key-entered and not read by the terminal. The merchant may show an imprint.

## Condition 10.4

Card-absent fraud: the cardholder did not authorise an online order. The merchant may show prior undisputed orders.

## Recommendation 21

Staff must not tell the customer that a suspicious transaction report is being filed.
"""


def _tiny(tmp: Path):
    (tmp / "docs").mkdir()
    (tmp / "docs" / "r.md").write_text(DOC, encoding="utf-8")
    reg = {"documents": [{"doc_id": "r", "title": "Rules", "publisher": "Test", "url": "-", "published": "2024",
                          "jurisdiction": "Test", "tier": 1, "type": "guide", "authority": "test", "language": "en",
                          "file": "r.md", "source": "project", "sha256": None}]}
    (tmp / "registry.json").write_text(json.dumps(reg), encoding="utf-8")
    index, _ = corpus.build(registry=tmp / "registry.json", project_dir=tmp / "docs", raw_dir=tmp / "raw",
                            index_dir=tmp / "index", embedder=LsaEmbedder(dims=8))
    qs = [{"id": "q1", "question": "What may a merchant show for an online order the cardholder did not authorise?",
           "answerable": True, "split": "dev", "origin": "phase3",
           "gold": [{"doc_id": "r", "quote": "prior undisputed orders", "section": "Condition 10.4"}]},
          {"id": "q2", "question": "Can staff tell a customer about a suspicious transaction report?", "answerable": True,
           "split": "test", "origin": "phase-e-sections",
           "gold": [{"doc_id": "r", "quote": "must not tell the customer", "section": "Recommendation 21"}]},
          {"id": "u1", "question": "What is the Mastercard reason code 4837?", "answerable": False, "split": "dev", "gold": []},
          {"id": "u2", "question": "How fast is a cheetah?", "answerable": False, "split": "test", "gold": []}]
    qpath, fpath = tmp / "q.jsonl", tmp / "frozen.json"
    qpath.write_text("".join(json.dumps(q) + "\n" for q in qs), encoding="utf-8")
    return index, qs, ev.freeze(qpath, fpath)


def test_v2_metrics_run_directory_and_append_only_log():
    from finguard.rag.retrieve import make_reranker
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        index, qs, frozen = _tiny(tmp)
        rr = make_reranker("lexical")
        res = ev.evaluate(index, qs, variants=("bm25", "hybrid_rerank"), reranker=rr)
        det = res["details"]
        assert {"p@5", "r@5", "r@10", "citation@1", "gold_label@5", "origin"} <= set(det.columns)
        row = det[(det.id == "q1") & (det.variant == "bm25")].iloc[0]
        assert row["hit@5"] and row["r@5"] == 1.0 and 0 < row["p@5"] <= 1 and row["gold_label@5"]
        labels = ev.label_accuracy(index, qs)
        assert labels["accuracy"] == 1.0 and labels["gold_quotes"] == 2
        out = tmp / "runs"
        payload = ev.write_run(res, index, frozen, "test", qs, rr, out_root=out, run_id="ret-test-1", index_dir=tmp / "index")
        assert (out / "ret-test-1" / "summary.csv").exists() and payload["faithfulness"]["status"] == "not run"
        assert 0 <= payload["abstention_accuracy"]["rule"]["all"]["accuracy"] <= 1
        assert {r["origin"] for r in payload["by_origin"]} == {"phase3", "phase-e-sections"}
        try:
            ev.write_run(res, index, frozen, "test", qs, rr, out_root=out, run_id="ret-test-1")
            raise AssertionError("an existing run must never be overwritten")
        except FileExistsError:
            pass
        ev.write_run(res, index, frozen, "test", qs, rr, out_root=out, run_id="ret-test-2")
        assert [r["run_id"] for r in json.loads((out / "runs.json").read_text())] == ["ret-test-1", "ret-test-2"]
        # legacy tables keep exactly the Phase 3 columns
        ev.write_report(res, index, frozen, out_dir=tmp / "legacy")
        assert (tmp / "legacy" / "phase3_retrieval_details.csv").read_text().splitlines()[0] == ",".join(ev.LEGACY_DETAIL_COLUMNS)


def test_serving_pointer_needs_an_evaluated_index():
    from finguard.rag.tool import deployed
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        index, _, _ = _tiny(tmp)
        ptr = tmp / "serving_index.json"
        try:
            corpus.set_serving_index(tmp / "index", pointer=ptr)
            raise AssertionError("an index without an evaluation must not be served")
        except RuntimeError:
            pass
        (tmp / "index" / "abstention.json").write_text(json.dumps({"index_version": index.version, "variant": "bm25",
                                                                    "threshold": 0.1, "reranker": "lexical-v1",
                                                                    "run_id": "ret-x"}), encoding="utf-8")
        rec = corpus.set_serving_index(tmp / "index", pointer=ptr)
        assert rec["index_version"] == index.version and rec["evaluation_run"] == "ret-x"
        assert corpus.serving_index_dir(ptr) == tmp / "index"
        retriever, variant = deployed(corpus.serving_index_dir(ptr))
        assert variant == "bm25" and retriever.index.version == index.version
        assert corpus.serving_index_dir(tmp / "missing.json") == corpus.INDEX_DIR   # no pointer: the Phase 3 index


def test_pins_record_revisions_and_strict_mode_refuses_unpinned_models(monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "pins.json"
        rec = pins.pin("org/embedder", "org/reranker", path=path, resolver=lambda name: (f"sha-{name[-3:]}", "test"))
        assert rec["models"]["org/embedder"]["revision"] == "sha-der" and rec["serving"] == {"embedder": "org/embedder",
                                                                                           "reranker": "org/reranker"}
        assert pins.revision("org/reranker", path) == "sha-ker" and rec["chunker"]["version"] == "v2"
        monkeypatch.setenv("FINGUARD_REQUIRE_PINS", "1")
        assert pins.resolve_revision("org/embedder", path) == "sha-der"
        try:
            pins.resolve_revision("org/other", path)
            raise AssertionError("an unpinned model must be refused in strict mode")
        except pins.PinError:
            pass
        rec["packages"]["scikit-learn"] = "0.0.1"
        path.write_text(json.dumps(rec), encoding="utf-8")
        assert any("scikit-learn" in p for p in pins.check(["lsa"], path))
        assert pins.check(["lsa", "lexical"], Path(d) / "absent.json") == []          # local models need no revision


def test_faithfulness_scoring_is_done_in_code():
    from finguard.rag import answer
    passages = [{"label": "S1", "doc_id": "r", "section": "Rules > Condition 10.4", "pages": None,
                 "text": "Card-absent fraud: the cardholder did not authorise an online order. The merchant may show prior undisputed orders."},
                {"label": "S2", "doc_id": "r", "section": "Rules > Condition 10.3", "pages": None,
                 "text": "Card-present fraud: the card was key-entered and not read by the terminal."}]
    q = {"id": "q1", "answerable": True, "split": "test",
         "gold": [{"doc_id": "r", "quote": "prior undisputed orders", "section": "Condition 10.4"}]}
    good = {"abstain": False, "claims": [{"text": "The merchant may show prior undisputed orders.", "source": "S1",
                                          "quote": "The merchant may show prior undisputed orders"}]}
    s = answer.score_answer(q, good, passages)
    assert s["faithfulness"] == 1.0 and s["citation_correct"] and not s["abstained"]
    bad = {"abstain": False, "claims": [
        {"text": "The merchant may show prior undisputed orders.", "source": "S2", "quote": "The merchant may show prior undisputed orders"},
        {"text": "Refunds are always automatic within 3 days.", "source": "S1", "quote": "Refunds are always automatic"}]}
    s = answer.score_answer(q, bad, passages)
    assert s["faithfulness"] == 0.0 and s["citation_correct"] is False
    assert s["reasons"] == ["quote not in the cited passage", "quote not in the cited passage"]
    un = {"id": "u1", "answerable": False, "split": "test", "gold": []}
    assert answer.score_answer(un, {"abstain": True, "claims": []}, passages)["abstention_correct"]
    summary = answer.summarise([answer.score_answer(q, good, passages), answer.score_answer(un, {"abstain": True}, [])])
    assert summary["faithfulness"] == 1.0 and summary["abstention_accuracy"] == 1.0


def test_real_corpus_labels_when_the_documents_are_present():
    """On the real Visa guide and FATF Recommendations (not in Git): the labels Phase 3 got wrong."""
    reg = {e["doc_id"]: e for e in corpus.load_registry()}
    paths = {k: corpus.locate(reg[k]) for k in ("visa_dispute_management", "fatf_recommendations")}
    if not all(p.exists() for p in paths.values()):
        raise SkipTest("published documents not in data/corpus/raw")
    from finguard.rag.parse import parse
    from finguard.rag.text import normalize_for_match
    visa = chunk_blocks(parse(paths["visa_dispute_management"]), "visa")
    fatf = chunk_blocks(parse(paths["fatf_recommendations"]), "fatf")

    def labels(chunks, quote):
        n = normalize_for_match(quote)
        return [c.section for c in chunks if n in normalize_for_match(c.text)]

    for lab in labels(visa, "This dispute applies when a cardholder claims they did not authorize or participate in a transaction"):
        assert "Condition 10.4" in lab, lab
    for quote, unit in (("prohibited from keeping anonymous accounts", "10. Customer due diligence"),
                        ("maintain, for at least five years, all necessary records on transactions", "11. Record-keeping"),
                        ("foreign politically exposed persons (PEPs)", "12. Politically exposed persons"),
                        ("financial institution secrecy laws do not inhibit", "9. Financial institution secrecy laws"),
                        ("make a suspicious transaction report (STR) to the financial intelligence unit (FIU), in accordance with Recommendation 20",
                         "INTERPRETIVE NOTE TO RECOMMENDATION 10")):
        found = labels(fatf, quote)
        assert found and unit in found[0], (quote, found)


class _QuotingLLM:
    """Stands in for an LLM: answers with the first words of S1, quoted exactly."""
    name, model = "fake", "fake-quoting-model"

    def complete(self, agent, system, user, context=None):
        from finguard.agents.llm import LLMResponse
        body = user.split("[S1]", 1)[1].split("\n", 2)[1]
        words = " ".join(body.split()[:8])
        return LLMResponse(json.dumps({"abstain": False, "claims": [{"text": words, "source": "S1", "quote": words}]}),
                           self.model, 0.0)


def test_answer_eval_writes_new_files_in_the_run(monkeypatch):
    from finguard.rag import answer
    from finguard.rag.retrieve import make_reranker
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        index, qs, frozen = _tiny(tmp)
        monkeypatch.setitem(ev.QUESTION_SETS, "test", (tmp / "q.jsonl", tmp / "frozen.json"))
        rr = make_reranker("lexical")
        res = ev.evaluate(index, qs, variants=("bm25",), reranker=rr)
        ev.write_run(res, index, frozen, "test", qs, rr, out_root=tmp / "runs", run_id="ret-a", index_dir=tmp / "index")
        out = answer.evaluate_run("ret-a", split="all", out_root=tmp / "runs", client=_QuotingLLM())
        assert out["questions"] == 4 and out["llm"] == "fake-quoting-model"
        assert out["answered"] >= 1 and out["faithfulness"] == 1.0        # quotes copied verbatim are supported
        files = sorted(p.name for p in (tmp / "runs" / "ret-a").iterdir())
        assert any(f.startswith("faithfulness_fake_") for f in files) and any(f.startswith("answers_fake_") for f in files)
        assert json.loads((tmp / "runs" / "ret-a" / "results.json").read_text())["faithfulness"]["status"] == "not run"
