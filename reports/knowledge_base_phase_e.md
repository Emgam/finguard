# Knowledge base, Phase E: section labels, pinned models, frozen evaluation v2

The Phase 3 knowledge base retrieved the right passages often enough (Hit@5 0.80) but cited many of them
under the wrong section: a Visa 10.4 passage labelled as part of condition 10.3, FATF Recommendation 10
text labelled "8. Non-profit organisations", interpretive notes nested under Recommendation 40. An
answer built on such a passage carries a wrong citation even when its content is right. This phase fixes
the labels, pins what retrieval depends on, and re-evaluates on a frozen question set that checks
citations. The Phase 3 index, tables and question set are unchanged and still reproduce.

## What was wrong, and why

Checked on the gold passages of the question set (the first chunk, in document order, that holds each
gold quote), the Phase 3 index labelled 32 of 58 correctly (0.55). Examples:

| Gold passage | Phase 3 label | Correct section |
| --- | --- | --- |
| Visa: "This dispute applies when a cardholder claims they did not authorize ..." (p. 29) | ... > What you can do to help prevent this dispute (end of 10.3) | Condition 10.4 - Other Fraud - Card-Absent Environment |
| FATF: "Financial institutions should be prohibited from keeping anonymous accounts ..." (p. 15) | 8. Non-profit organisations | 10. Customer due diligence |
| FATF: originator and beneficiary information on wire transfers (p. 18) | 15. New technologies | 16. Payment transparency |
| FATF: STR to the FIU, interpretive note to R.10 (p. 67) | ... > 40. Other forms of international cooperation > E. RESOURCES ... | INTERPRETIVE NOTE TO RECOMMENDATION 10 |
| BCT circular: no anonymous accounts (p. 13) | Art. 41 | Art. 43 |
| Investigation playbook: who decides on an STR | 6. Outcomes | 7. Escalation |

Causes, in the parser and the chunker:

1. Heading levels were capped at 3, so a 13 pt condition heading and its 11 pt sub-headings, or a 14 pt
   FATF group title and its 12 pt recommendations, had the same level and replaced each other in the path.
2. Consecutive heading lines were joined whatever their font size ("CUSTOMER DUE DILIGENCE AND
   RECORD-KEEPING" + "10. Customer due diligence" became one heading).
3. A short section absorbed the next headings inline, and the chunk kept the label of the section where
   its text began: the text of Recommendation 10 was filed under Recommendation 8.
4. The large title "THE FATF RECOMMENDATIONS" was dropped as a copy of the small running header, so all
   forty recommendations sat under the INTRODUCTION.
5. Interpretive notes and annexes were nested under the last recommendation; rows of the FATF
   numbering table ("17 R.9 Reliance on third parties") and lines continuing a sentence ("... set out in"
   / "Recommendation 10.") were read as headings.

## What changed

* **Parser and chunker v2** (`src/finguard/rag/parse.py`, `chunk.py`; default since this phase): one level
  per heading size; heading lines joined only at the same size and never onto a citeable heading; interpretive
  notes, annexes and glossaries top-level; table rows and sentence continuations are text; the large title
  kept. A citeable unit (Condition 10.4, Recommendation 12, Article 43, Guideline 3, a numbered section,
  an annex) always starts a chunk and ends it; short sub-sections still share a chunk, which never climbs
  more than one level, and is labelled with the path all its text shares (merged sub-sections listed in
  `subsections`); a remainder shorter than 120 tokens joins the previous chunk only inside the same unit.
  **v1 is kept unchanged** (`--chunker v1`): it rebuilds the delivered Phase 3 index chunk for chunk.
* **Pins** (`corpus/retrieval_pins.json`, `finguard.rag.pins`): model revisions (commit SHA) for the E5
  embedder and the cross-encoder, the installed versions of sentence-transformers, transformers, tokenizers,
  torch, huggingface-hub and scikit-learn, and the chunker settings. Models are loaded at the pinned
  revision; `FINGUARD_REQUIRE_PINS=1` / `--require-pins` refuses an unpinned model or a package version
  that differs. The index version now includes the embedder revision.
* **Question set v2** (`corpus/questions_v2.jsonl`, frozen 2026-12-16, SHA-256 `820b811d...`): the 60
  Phase 3 questions unchanged, each gold passage given its expected section (read from the source
  documents), plus 14 section-sensitive questions (12 answerable: Visa 10.3/10.4/10.5, FATF R.8, 9, 12, 13,
  15, 19 and the interpretive note to R.10, EBA Guideline 4, BCT Art. 44; 2 unanswerable: "Recommendation
  41", "condition 10.6"). Frozen before the v2 index was evaluated. The v1 set stays frozen as it was.
* **Metrics**: Hit@1, Hit@5, MRR@10, Precision@5, Recall@5/@10, citation@1 (the top passage is from a gold
  document and its label names the expected section), gold_label@5 (the retrieved gold passage carries the
  expected label), label accuracy (independent of ranking), abstention accuracy and balanced accuracy.
* **Runs**: each evaluation writes `reports/retrieval/<run_id>/` (summary, by split, by origin, details,
  results with the full configuration and pins, abstention threshold) and is listed in the append-only
  `reports/retrieval/runs.json`; an existing run is never overwritten. `compare RUN_A RUN_B` gives paired
  bootstrap intervals. `reports/tables/phase3_*` are written only by the frozen Phase 3 stage.
* **Serving**: the `policy_search` tool serves the index named in `corpus/serving_index.json`
  (`python -m finguard.rag serve --index-dir data/corpus/index_v2`, refused unless that exact index version
  was evaluated); without the file it keeps serving the Phase 3 index.
* **Faithfulness** (`finguard.rag.answer`, `answer-eval`): an LLM answers from the evaluated retriever's
  passages with claim / source / verbatim quote; support, citation correctness and abstention are scored in
  code. It needs an LLM and has **not been run** (see below).

## Results (frozen question set v2, LSA embedder, lexical re-ranker)

Both runs on the same 62 answerable and 12 unanswerable questions; only the chunker differs. Run IDs:
`ret-20261216-114534-v1-lsatfidfsvd256-lexicalv1-qv2` (Phase 3 index, 657 chunks, version 4e38771857537a9d) and
`ret-20261216-114558-v2-lsatfidfsvd256-lexicalv1-qv2` (v2 index, 761 chunks, version 9d8bd00bbca155fe).

| Variant | Chunker | Hit@1 | Hit@5 | MRR@10 | P@5 | R@5 | R@10 | citation@1 | gold_label@5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 (chosen on dev, both runs) | v1 | 0.500 | 0.806 | 0.619 | 0.171 | 0.806 | 0.871 | 0.339 | 0.520 |
| | v2 | 0.516 | 0.790 | 0.629 | 0.168 | 0.790 | 0.903 | **0.597** | **0.939** |
| dense (LSA) | v1 | 0.548 | 0.790 | 0.650 | 0.171 | 0.790 | 0.871 | 0.323 | 0.531 |
| | v2 | 0.452 | 0.742 | 0.594 | 0.161 | 0.742 | 0.887 | 0.484 | 0.935 |
| hybrid | v1 | 0.516 | 0.806 | 0.641 | 0.174 | 0.806 | 0.903 | 0.339 | 0.520 |
| | v2 | 0.516 | 0.806 | 0.632 | 0.174 | 0.806 | 0.871 | 0.581 | 0.940 |
| hybrid_rerank | v1 | 0.548 | 0.806 | 0.654 | 0.177 | 0.806 | 0.855 | 0.355 | 0.520 |
| | v2 | 0.565 | 0.758 | 0.654 | 0.168 | 0.758 | 0.871 | 0.597 | 0.936 |

Paired differences, v2 minus v1 (question-level bootstrap, 1,000 resamples, seed 0):

| Variant | Hit@1 | Hit@5 | MRR@10 | citation@1 |
| --- | --- | --- | --- | --- |
| bm25 | +0.016 [-0.065, +0.097] | -0.016 [-0.048, 0.000] (1 question lost, none gained) | +0.009 [-0.040, +0.062] | **+0.258 [+0.145, +0.371]** (16 better, 0 worse) |
| hybrid_rerank | +0.016 [-0.065, +0.097] | -0.048 [-0.113, +0.016] | +0.001 [-0.051, +0.058] | **+0.242 [+0.129, +0.355]** |
| dense | -0.097 [-0.210, +0.032] | -0.048 [-0.113, +0.016] | -0.055 [-0.134, +0.021] | +0.161 [+0.048, +0.290] |

Label accuracy (first chunk holding each gold quote): **0.552 -> 0.983** (32 -> 57 of 58). The one
remaining miss is q06: the RDR passage shares a chunk with the Verifi Order Insight paragraph and is
labelled with their parent "Early Resolution Tools" (RDR listed in `subsections`). Counting every chunk
that holds a gold quote, 0.507 -> 0.859; the rest are correct labels of re-quotations (the EBA
consultation feedback quoting Guideline 1).

On the 50 Phase 3 questions alone (bm25): Hit@5 0.80 -> 0.80, Hit@1 0.50 -> 0.46, citation@1 0.36 -> 0.56.
On the 12 new answerable questions: citation@1 0.25 -> 0.75 (these were written to test citations, so
they are reported apart).

Abstention (rule unchanged: grounding check, threshold tuned on dev alone), test half: v1 5/6 unanswerable
refused, 9/29 answerable wrongly refused (accuracy 0.714); v2 5/6 and 10/29 (0.686). Over all 74
questions: 0.730 -> 0.689 (19 -> 22 answerable questions declined).

### Reading the results

* The fix does what it was for: a retrieved passage now carries the right section in 94% of cases
  instead of 52%, and the top passage gives a correct citation for 60% of questions instead of 34%. Both
  intervals exclude zero.
* Retrieval itself is unchanged for the variant selected on the development half (bm25): one question
  fewer in the top 5, within noise. The LSA dense retriever is worse on v2 chunks (smaller, more numerous)
  and pulls hybrid_rerank's Hit@5 down by 3 questions net; the intervals include zero but the direction
  is consistent, so it is reported as a likely cost, not dismissed. LSA is the offline fallback; the
  E5 embedder and the cross-encoder are the intended models and are evaluated on your machine.
* Abstention is slightly worse (3 more answerable questions declined overall). The Phase 3 abstention
  rule already declined a third of the answerable questions; it is not retuned here.
* Precision@5 is bounded near 0.2 because most questions have one gold quote; it is reported for
  completeness, Recall@5 is the informative one.

### How the chunker was settled (disclosed)

A first draft of v2 without the within-unit short-tail rule was evaluated on the same frozen set
(citation@1 0.597, Hit@5 0.790 for bm25; hybrid_rerank Hit@5 0.742). The tail rule (v1's own short-tail
merge, restricted to one citeable unit) was then added for a structural reason (boilerplate "Related
Guidance" paragraphs had become chunks of their own) and adopted because the development half did not
get worse (bm25, the chosen variant, identical on dev; the other variants within one question). The draft
runs were not kept in reports/retrieval because the code that produced them no longer exists; their
numbers are given here. No other setting was changed after evaluation.

## Not done here, and why

* **E5 embedder and cross-encoder**: huggingface.co is not reachable from the build environment, so neither
  model could be downloaded, pinned or evaluated. `corpus/retrieval_pins.json` has their names with no
  revision; the served configuration stays LSA + lexical until `python -m finguard.rag pin` is run where
  the Hub is reachable.
* **Answer faithfulness**: needs an LLM (Groq on your machine). Every run's `results.json` says
  `faithfulness: not run`; `answer-eval` writes its results next to the run.
* **Serving v2**: deliberate, after the v2 stage has run on your machine (`serve`).

## Reproduce

```bash
python -m finguard.rag verify-phase3                    # Phase 3 tables re-derived in a temp folder: PHASE 3 REPRODUCED
dvc repro knowledge_base_v2                             # v2 index + a new run in reports/retrieval/
python -m finguard.rag compare <v1 run> <v2 run>        # paired intervals
python -m finguard.rag serve --index-dir data/corpus/index_v2
```
