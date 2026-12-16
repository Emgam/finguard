# Project status against the audit plan

As of 16 December 2026, checked against branch `phase-e` at `b46b3ed` plus the close-out commit. The plan is the
prioritized implementation plan of the repository audit of 22 November 2026 (23 steps; the audit itself is kept
outside the repository, so each row names its step), plus the open items of the remediation brief.

Of the 23 plan steps, 14 are done, 4 partial, 1 drafted and 4 not done. M1 is open, so the challenger stays
unpromoted on purpose; drift monitoring and final validation are not done.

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
| 12 · Score drift and alert share, later window | Partial | `reports/monitoring/drift_later.summary.json`; shadow replay `summary.json` (step 14) | Input drift only: 0 of 15 columns, stable. Alert share from the replay: High 1.02% + Medium 4.25% = 5.27% (policy 5% ± 50%). Score PSI not computed; `drift.py` still marks the later score as no |
| 13 · Challenger | Done | `artifacts/registry.json` (`lgbm_label_history_30d-v1`, alias challenger); `reports/challenger/label_history_30d/gate_report.json` | G1-G10 pass; test PR-AUC +0.067 [+0.052, +0.085] over the champion |
| 14 · Shadow replay | Done | `reports/challenger/label_history_30d/shadow-label_history_30d-20261215T193933-63bdbc19/summary.json` | 506,691 later rows; same band 97.2%, Spearman 0.728; labelled a replay |
| 15 · Rollback | Done | `registry.rollback()`; `tests/test_challenger.py`; registry history | Exercised on the real registry: promotion 2026-12-15 19:51, rollback 20:14 |
| 16 · Model card | Draft | `reports/model_cards/lgbm_numeric-v1.md` | Hand-written from the registry, the gate report and the Phase 2 tables; no generator |
| 17 · Service metrics and monitoring panel | Not done | - | Health has no per-route latency or error counts; the dashboard has no drift panel |
| 18 · Analyst decisions read back | Not done | - | No analyst decisions are recorded yet |
| 19 · Retrieval pins | Partial | `corpus/retrieval_pins.json`; `src/finguard/rag/pins.py` | Revisions enter the index version; E5 and cross-encoder revisions are empty (Hugging Face not reached) |
| 20 · S2 section-label fix | Partial | `src/finguard/rag/parse.py`, `chunk.py`; `tests/test_rag_sections.py`; `reports/knowledge_base_phase_e.md` | Built and evaluated in `index_v2`: label accuracy 0.552 to 0.983, citation@1 0.339 to 0.597, reproduced in run `ret-20261216-141009`. Not served |
| 21 · E5 and cross-encoder evaluation (the E5 run) | Not done | README, Knowledge base (commands) | Needs Hugging Face access; the Phase 3 E5 figures remain in the run log only |
| 22 · Agent evaluation on the deployed index | Not done | `reports/tables/phase4_agent_summary_scripted.json` | The scripted run used index `e625b14c7e7c862f` (Phase 3 chunks, E5 + cross-encoder). The served index is the Phase 3 index in `data/corpus/index` (`4e38771857537a9d`, LSA, in the Phase 3 tables and example reports). The agents never used `index_v2` |
| 23 · Evidence files | Partial | `reports/tables/phase5_demo_<llm>.json`, `reports/tables/phase5_release_check.json` (2026-12-16) | Agent evaluation is scripted only; no real-LLM evaluation exists |
| Drift monitoring (remediation Phase D) | Not done | `src/finguard/mlops/drift.py` | No later-window score drift and no schedule; a single-window run drops the other window from `drift.json` and `drift_trend.csv` |
| M1: 30-day label delay holds in operations | Open | Registry history; challenger `gate_report.json` | Waiting on written confirmation from operations; the placeholder attestation was revoked on 2026-12-15 |
| Challenger promotion | Open | `artifacts/registry.json` aliases | Deliberately not promoted while M1 is open; champion stays `lgbm_numeric-v1` |
| Final validation (remediation Phase F) | Not done | - | No clean-clone rebuild of the whole pipeline; the release check of 2026-12-16 is the nearest evidence |

Registry records to read with care: the champion's promotion on 2026-11-08 lists a placeholder approver
("Your Name"), and the mistaken promotion on 2026-12-15 lists "Full name, role". The registry is append-only,
so both entries stay; the model card (`reports/model_cards/lgbm_numeric-v1.md`) discloses them.
