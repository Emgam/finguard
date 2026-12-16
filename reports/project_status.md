# Project status against the audit plan

As of 16 December 2026, checked against branch `phase-e` with the close-out commits of that day. The plan is the
prioritized implementation plan of the repository audit of 22 November 2026 (23 steps; the audit itself is kept
outside the repository, so each row names its step), plus the open items of the remediation brief and of Project
Report v3.0.

Of the 23 plan steps, 19 are done, 1 partial and 3 not done, checked against branch `phase-e` with the close-out commits of 16 December. M1 is open, so the challenger stays unpromoted on purpose. With the free local model most LLM drafts fell back to the fixed path, so the real-LLM citation criterion is not met; final validation is not done.

| Step | Status | Evidence | Note |
| --- | --- | --- | --- |
| 1 · Baseline manifest and test-ID check | Done | `reports/audit/baseline_manifest.json`; `python -m finguard.baseline check` | BASELINE VALID on `phase-e` |
| 2 · Resume logic | Done | `src/finguard/phase2.py` `_done()`; `artifacts/fingerprints/` | `info.json` alone never counts as done |
| 3 · Environment lock | Done | `requirements-lock.txt`; `environment` in new registry entries | Older registry entries unchanged |
| 4 · Pipeline recorded in DVC | Done | `dvc.lock`; README, What is stored where | Cache is local; a folder remote is documented |
| 5 · Calibration stage | Done | `phase2 --stage calibrate`; `artifacts/phase2/model_bundle_check.json` | Writes the bundle only when it is absent |
| 6 · README on what Git holds | Done | README, What is stored where |  |
| 7 · Feature-group map | Done | `reports/tables/phase2_feature_groups.csv` | 473 inputs: 404 transaction, 36 identity, 8 entity, 25 missingness |
| 8 · Metrics by identity presence | Done | `reports/tables/phase2_identity_groups.csv` | PR-AUC 0.740 with an identity record, 0.351 without |
| 9 · Transaction-only variant | Done | `artifacts/phase2/variant_transaction_only/`; `reports/tables/phase2_variants.csv` | PR-AUC 0.569 vs 0.580: -0.012 [-0.019, -0.004] |
| 10 · Entity status as a tested function | Done | `src/finguard/phase2_eval.py` `entity_status()`; `reports/tables/phase2_entity_groups_v2.csv` | Never seen split into first transaction (0.494) and earlier transactions (0.276) |
| 11 · Batch scoring of the later file | Done | `src/finguard/batch.py`; checks G2 and G10 in `reports/challenger/label_history_30d/gate_report.json` | Batch and online paths equal the training features (85,430 and 500 rows); predictions in `reports/inference/` are not in Git |
| 12 · Score drift and alert share, later window | Done | `reports/monitoring/drift_later.summary.json` (`score_source`: the shadow replay) | Champion score PSI 0.005, alert share 5.3% (4.5-6.4% per 30-day slice); 0 of 15 inputs drifted overall, 5 of 15 in days 362-394; stable |
| 13 · Challenger | Done | `artifacts/registry.json` (`lgbm_label_history_30d-v1`, alias challenger); `reports/challenger/label_history_30d/gate_report.json` | G1-G10 pass; test PR-AUC +0.067 [+0.052, +0.085] over the champion |
| 14 · Shadow replay | Done | `reports/challenger/label_history_30d/shadow-label_history_30d-20261215T193933-63bdbc19/summary.json` | 506,691 later rows; same band 97.2%, Spearman 0.728; labelled a replay |
| 15 · Rollback | Done | `registry.rollback()`; `tests/test_challenger.py`; registry history | Exercised on the real registry: promotion 2026-12-15 19:51, rollback 20:14 |
| 16 · Model card | Done | `reports/model_cards/lgbm_numeric-v1.md` | Hand-written; every figure cites its source file. No generator: not needed for the deliverable |
| 17 · Service metrics and monitoring panel | Not done | - | Health has no per-route latency or error counts; the dashboard has no drift panel |
| 18 · Analyst decisions read back | Not done | - | No analyst decisions are recorded yet |
| 19 · Retrieval pins | Partial | `corpus/retrieval_pins.json`; `src/finguard/rag/pins.py` | Revisions enter the index version; E5 and cross-encoder revisions are empty (Hugging Face not reached) |
| 20 · S2 section-label fix | Done | `src/finguard/rag/parse.py`, `chunk.py`; `tests/test_rag_sections.py`; `reports/knowledge_base_phase_e.md`; `corpus/serving_index.json` | `index_v2` served since 2026-12-16: label accuracy 0.552 to 0.983, citation@1 0.339 to 0.597 (run `ret-20261216-141009`) |
| 21 · E5 and cross-encoder evaluation (the E5 run) | Not done | README, Knowledge base (commands) | Needs about 0.5 GB of Hugging Face models plus torch; not attempted. The Phase 3 E5 figures remain in the run log only |
| 22 · Agent evaluation on the deployed index | Done | `reports/agents/index-9d8bd00bbca155fe/` | Scripted, on the served `index_v2`: 20 cases, outcome accuracy 1.00, policy compliance 1.00, numbers traceable 1.00, claims cited 1.00. The earlier run on index `e625b14c7e7c862f` stays in `reports/tables/` |
| 23 · Evidence files | Done | `reports/tables/phase5_release_check.json`, `phase5_demo_ollama.json`, `phase5_demo_groq.json` | Release check: all 7 gates passed, 220 tests. Demo 55.0 s with Ollama and 7.1 s with Groq, both written by the fallback path (the local 3B model ran past the API's 40 s budget; Groq refused with HTTP 403): the 60 s target is met on the fallback path |
| Real-LLM agent evaluation (local Ollama qwen2.5:3b, free) | Partial | `reports/tables/phase4_agent_summary_ollama.json`, `phase4_agent_cases_ollama.csv` | 20 cases, about 102 s each; the fixed fallback wrote 16 of 20 reports (fallback rate 0.80). Final reports: outcome accuracy 1.00, policy compliance 1.00, numbers traceable 1.00. The first-draft citation criterion (at least 90%) is not met with this model |
| Answer faithfulness (at least 90% of claims supported) | Not done | `python -m finguard.rag answer-eval` | A run with Ollama was started and stopped; no result |
| Abstention (at least 8 of 10 unanswerable refused) | Done | `reports/retrieval/ret-20261216-141009-v2-lsatfidfsvd256-lexicalv1-qv2/results.json` | 9 of the 10 original unanswerable questions refused on `index_v2` (11 of 12 with the two new ones); 22 of 62 answerable questions declined (Phase 3: 16 of 50). Not retuned |
| Drift monitoring (remediation Phase D) | Partial | `src/finguard/mlops/drift.py`; `reports/monitoring/injected/` | Later-file score drift computed; an injected shift is detected (12 of 15 inputs, retrain review); a one-window run keeps the other window. No schedule, no service metrics |
| Phase 6 exit criterion: drift detected and reported, evaluation tables complete | Partial | `reports/monitoring/`; `reports/project_status.md` | Met for drift: reported on the real later period (stable, score PSI 0.005) and detected on an injected shift. Champion/challenger compared, shadow replay and rollback exercised, model card written. Open: M1, the E5 run, answer faithfulness, service metrics |
| M1: 30-day label delay holds in operations | Open | Registry history; challenger `gate_report.json` | Waiting on written confirmation from operations; the placeholder attestation was revoked on 2026-12-15 |
| Challenger promotion | Open | `artifacts/registry.json` aliases | Deliberately not promoted while M1 is open; champion stays `lgbm_numeric-v1` |
| Final validation (remediation Phase F) | Not done | - | No clean-clone rebuild of the whole pipeline; the release check of 2026-12-16 (all 7 gates passed) is the nearest evidence |

Registry records to read with care: the champion's promotion on 2026-11-08 lists a placeholder approver ("Your Name"), and the mistaken promotion on 2026-12-15 lists "Full name, role". The registry is append-only, so both entries stay; the model card discloses them.
