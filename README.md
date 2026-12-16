# FinGuard AI

Decision-support prototype for card-not-present payment fraud review, built on the IEEE-CIS
Fraud Detection dataset. **This repository is in Phase 5: a FastAPI service and an analyst dashboard
(alert queue, case view, assistant, cases) in a Docker container, with GitHub Actions running the
gates. Phases 1-4 built the data foundation, the calibrated model with reasons, the cited knowledge
base and the LLM orchestrator whose reports are checked against an evidence policy in code. An MLOps
layer adds data contracts (Pandera), experiment tracking and a model registry (MLflow), a
reproducible pipeline with data and model versioning (DVC) and drift monitoring (Evidently).**

> IEEE-CIS has **no customer identifier**. All grouping of transactions in this project is a
> heuristic **proxy entity** (card1 + addr1 + first-seen day), never a customer.

## Project status (16 December 2026)

- **Model.** Champion `lgbm_numeric-v1`, test PR-AUC 0.580 [0.552, 0.609]. Challenger
  `lgbm_label_history_30d-v1` is registered and passes gates G1-G10, but is deliberately not promoted: manual
  check M1 (the 30-day label delay holds in operations) waits on written confirmation from operations.
- **Agents.** Scripted evaluation on the served index: all exit criteria met
  (`reports/agents/index-9d8bd00bbca155fe/`). With a free local LLM (Ollama qwen2.5:3b) the fixed fallback
  wrote 16 of 20 reports, so the LLM's own citation rate is not shown (`phase4_agent_summary_ollama.json`).
  No hosted-LLM evaluation.
- **Knowledge base.** The `policy_search` tool serves `index_v2` (section-aware chunker) since 16 December
  2026 (`corpus/serving_index.json`); the Phase 3 index stays frozen.
- **Monitoring.** Later-file score drift: PSI 0.005, alert share 5.3%, stable. An injected shift is detected
  (12 of 15 inputs, retrain review).
- **Not done.** E5 and cross-encoder evaluation, answer faithfulness, service metrics and monitoring panel,
  analyst-decision readback, final clean-clone validation.

Step-by-step status against the audit plan: `reports/project_status.md`. Model card:
`reports/model_cards/lgbm_numeric-v1.md`.

## MLOps: contracts, tracking and registry, pipeline, monitoring

```bash
pip install -e ".[mlops]"                     # MLflow, Evidently, DVC (Pandera is a core dependency)
python -m finguard.mlops check                # the four tools: installed, configured, working
```

| Tool | What it does here | Command | Output |
| --- | --- | --- | --- |
| **Pandera** | Data contracts between steps: raw files as read, the joined interim tables (join correctness, `day` / `rel_hour` derived from `TransactionDT`, split coverage, later file strictly later), the feature matrix (the model's exact 473 columns in order, float32, no infinities, entity and frequency features >= 0, integer category codes) and the model outputs (probability in [0, 1], score 1-99, band consistent with the frozen thresholds, calibration monotone). Errors fail; known-to-move properties (a new card network, the alert share of a later month) are warnings. | `python -m finguard.mlops contracts [--stage data\|model]` | `reports/tables/contracts_{data,model}.json` |
| **MLflow** | One run per trained model, retrieval evaluation, agent evaluation and drift report (params, metrics, learning curve, artifacts, figures); the calibrated scorer (LightGBM + isotonic + bands, `mlops/scorer_model.py`) registered as `finguard-fraud-scorer`, with the `champion` alias set by the same human promotion step as the file registry. | `python -m finguard.mlops track sync` (backfill, idempotent), `mlflow ui --backend-store-uri sqlite:///mlflow.db` | `mlflow.db`, `mlruns/` (local, not in Git) |
| **DVC** | The pipeline as 25 stages (`dvc.yaml`: ingest -> validate -> contracts -> features -> models -> calibration check -> group evaluation -> transaction-only variant -> reports -> contracts -> gate -> knowledge base (Phase 3 frozen, v2) -> agents -> monitoring -> metrics), params (`params.yaml`, `SPLIT_DAYS` / `RANDOM_SEED` from `config.py`), cached data and model files, metrics and plots. **No DVC remote is configured: the cache is local to each machine** (see [What is stored where](#what-is-stored-where)). | `dvc dag`, `dvc repro`, `dvc status`, `dvc metrics show`, `dvc plots show` | `dvc.lock`, `.dvc/cache` (local), `reports/metrics/*.json` |
| **Evidently** | Drift of readable inputs and of the calibrated score against the validation month (where calibration and thresholds were frozen): the test month and its weeks, Kaggle's unlabelled later file and its 30-day slices; FinGuard's own PSI as a cross-check; a stable / review / retrain-review decision (thresholds in `params.yaml`). | `python -m finguard.mlops drift [--fail-on retrain]` | `reports/monitoring/drift_*.html` (Evidently), `drift_*.summary.json`, `drift_trend.csv` |

Where they are wired in: the data gate (`make validate`) runs the data contracts; `phase2 --stage
features` refuses to cache a matrix that breaks its contract; `finguard.gate` fails without passing
contracts for both the data and the model; `phase2`, `phase2b`, `rag evaluate` and `agents evaluate`
log their runs to MLflow when it is installed (never failing the step); `registry register` and
`registry promote` mirror to the MLflow registry; `tools/release_check.py` adds the contracts and
the monitoring gates; CI's `mlops` job installs the three libraries, runs `mlops check --strict`, the
MLOps tests (including a LightGBM scorer registered, aliased and reloaded) and `dvc dag`.

Results on the IEEE-CIS data and the delivered model (`lgbm_numeric-v1`): all 11 contracts pass;
the MLflow-registered champion reproduces the serving scorer exactly (raw score, probability and band
on test rows); drift, reference = validation month: test month 1 of 15 inputs drifted
(`R_emaildomain`), score PSI 0.010, alert share 5.6% against a plan of 5%, PR-AUC 0.580 against 0.659
on the reference (the reference was used for early stopping, so a drop is expected; the review
threshold is a 15% relative drop): **stable** for the month, while its second and third weeks reach
only PR-AUC 0.54-0.55 and are flagged for review; later file 0 of 15 inputs drifted overall, but its
last 30-day slice (days 362-394) shows 5 of 15: the slice to watch. The later file's score is the
champion's own, read from the run that already scored it (a champion batch run, else the shadow replay;
named in `score_source`): score PSI 0.005 and alert share 5.3% over the file, 4.5%-6.4% per 30-day slice,
all **stable**. An injected shift of the test month (`python -m finguard.mlops drift --window test
--inject`, the shift is `INJECTED_SHIFT` in `drift.py`) is detected: 12 of 15 inputs drifted, **retrain
review**; it writes only to `reports/monitoring/injected/`.

First use of DVC on a machine that already has the outputs (nothing is retrained; the repository
is already initialised for DVC, so no `dvc init`):

```bash
python -m finguard.mlops pipeline            # dvc.yaml checks, and which stages have all their outputs
python -m finguard.mlops pipeline --commit   # dvc commit -f those stages (hash + copy into .dvc/cache), then dvc status
git add dvc.lock && git commit -m "dvc: record existing outputs"
dvc dag                                      # the pipeline graph
dvc status                                   # what is out of date; `dvc repro` reruns only that
```

Stages whose outputs are not all on the machine are listed and left out of `dvc.lock`; `dvc status`
then reports them, and `dvc repro` would rebuild them. A remote (`dvc remote add -d ...`, `dvc push`)
is only worth adding once there is real shared storage; until then nothing leaves the machine.

## Phase 5: API, dashboard, CI/CD

```bash
pip install -e ".[api]"                       # FastAPI, uvicorn, httpx
python -m finguard.api serve                  # dashboard http://127.0.0.1:8000/  API docs /docs
python -m finguard.api serve --world synthetic --llm scripted   # without the data: invented transactions
python -m finguard.api demo                   # exit criterion: timed alert-to-report run (< 60 s)
python tools/release_check.py                 # every gate on the real data, model and index
docker compose up --build -d                  # the container (mounts data/ and artifacts/)
```

| Piece | Where |
| --- | --- |
| Endpoints and their JSON-schema contract; versions on every reply | `src/finguard/api/service.py` |
| HTTP layer: FastAPI (OpenAPI at `/docs`), Starlette if FastAPI is absent | `app.py` |
| Evidence source: real data, model and index, or the synthetic demo world | `world.py`, `synthetic.py` |
| Dashboard: alert queue, case view (score, reasons, flags, proxy entity), investigation and report, assistant, cases, analyst decisions | `static/dashboard.html` |
| Health check and the timed alert-to-report demo (standard library) | `client.py` |
| Container | `Dockerfile`, `docker-compose.yml` |
| CI: lint, tests, container deployment gate | `.github/workflows/ci.yml` |
| Every gate on the real data | `tools/release_check.py` |

Endpoints: `GET /api/health`, `/api/versions`, `/api/alerts`, `/api/transactions/{id}`,
`POST /api/investigations`, `POST /api/chat`, `GET /api/cases`, `/api/cases/{id}`,
`/api/cases/{id}/report.md`, `POST /api/cases/{id}/decision`. Every reply carries the model,
index and prompt versions (`X-FinGuard-*` headers and a `versions` field). The alert queue is the
test month scored once by the served model (High and Medium bands); the registry's champion alias
must be the served model (`FINGUARD_REQUIRE_CHAMPION=1` refuses to start otherwise). The API starts
at once and loads the data in the background (`/api/health` answers 503 until ready). An
investigation gets `FINGUARD_API_TIME_BUDGET` seconds (default 40) and its LLM calls are cut 10 s
after that, so alert-to-report stays under 60 s: past the budget the fallback path writes the report
and says so.

Exit criteria (Project Report v3.0): alert-to-report demo under 60 s (`python -m finguard.api demo`,
written to `reports/tables/phase5_demo_<llm>.json`) and CI green on a pull request. The release check of
16 December 2026 passed all 7 gates (`reports/tables/phase5_release_check.json`). The demo times one
investigation: 55.0 s with Ollama and 7.1 s with Groq (`phase5_demo_ollama.json`, `phase5_demo_groq.json`),
both written by the fallback path (the local 3B model ran past the API's 40 s budget; Groq refused the
request), so the 60 s target is met on the fallback path. It is a timing, not a measure of report quality. CI cannot run the
gates that need the Kaggle data, the model files or the downloaded documents (they are not in Git);
it runs lint, the synthetic tests and the container on the synthetic world, and
`tools/release_check.py` runs the rest locally (`reports/tables/phase5_release_check.json`).
The Docker image pins nothing by default; put a `constraints.txt` (numpy, pandas, scikit-learn,
scipy, lightgbm, pyarrow versions of the machine that trained the model) next to the Dockerfile so
the container unpickles the artifacts with the same versions.

## Phase 4: orchestrator and agents

```bash
python -m finguard.agents investigate "Investigate alert TX-3554656"          # LLM: auto (Groq, then Ollama)
python -m finguard.agents investigate "What does Visa dispute condition 10.4 cover?"
python -m finguard.agents evaluate                       # 20 scripted cases, orchestrated vs fallback
```

| Piece | Where |
| --- | --- |
| Six tools with JSON schemas (score, explain, entity history, indicator map, policy search, case store) | `src/finguard/agents/tools.py`, `schemas.py` |
| LLM orchestrator, investigation agent, report agent (versioned prompts) | `agents.py`, `prompts/*.md`, `prompt_store.py` |
| Evidence-policy validator (code, not a prompt) | `policy.py` |
| Graph: LangGraph when installed, built-in engine otherwise; budgets; fallback path | `graph.py` |
| Reports (Facts by template), traces, case database | `report.py`, `trace.py`, `case_store.py` |
| 20 scripted cases and agent metrics | `cases/scripted_cases.jsonl`, `evaluate.py` |

LLM (`--llm` or `FINGUARD_LLM`). The default is **`auto`**: Groq `openai/gpt-oss-120b` (free tier,
`GROQ_API_KEY`) first; when Groq cannot answer (no key, no network, rate limit), Ollama
`qwen2.5:3b-instruct-q4_K_M` (Qwen2.5 3B, Q4_K_M quantization) on this computer; when neither answers,
the fixed fallback path writes a template report. Each report's run record names the model that
wrote it. Scores, probabilities, bands and SHAP reasons are always computed in Python by the tools
(LightGBM, isotonic calibration, TreeSHAP); the LLM only plans and writes, and the evidence policy
rejects any number that is not in a tool output.

| `--llm` | Cost | Settings |
| --- | --- | --- |
| `auto` (default) | free | Groq, then Ollama, then the template report |
| `groq` | free tier (rate-limited) | `GROQ_API_KEY`; `GROQ_MODEL` (default `openai/gpt-oss-120b`) |
| `ollama` | free, offline | Ollama's native API at `OLLAMA_BASE_URL` (default `http://localhost:11434`); `OLLAMA_MODEL` (default `qwen2.5:3b-instruct-q4_K_M`); context window `FINGUARD_OLLAMA_NUM_CTX` (default 8192; Ollama's own default of 4096 would cut the evidence) |
| `gemini`, `openrouter` | free tiers | `GEMINI_API_KEY` + `GEMINI_MODEL`; `OPENROUTER_API_KEY` + `OPENROUTER_MODEL` |
| `openai`, `anthropic` | paid or self-hosted | `FINGUARD_LLM_BASE_URL`, `FINGUARD_LLM_API_KEY`, `FINGUARD_LLM_MODEL`; `ANTHROPIC_API_KEY` |
| `scripted`, `none` | free, no LLM | deterministic test model; template report |

Groq and Ollama run lean (`FINGUARD_AGENT_LEAN=1`: the report agent works from the evidence
directly, two LLM calls instead of three) with shortened passages (`FINGUARD_PROMPT_PASSAGE_CHARS`,
700 and 600; quotes stay verbatim), which keeps an investigation within Groq's free per-minute token
limit and Ollama's context window. A rate-limited call waits for the provider's `retry-after`; in the
`auto` chain Groq waits at most 15 s before Ollama takes over, and an unreachable member is skipped for
60 s. The evaluation runs in parts with `--cases c01-c10` and `--resume`. Reports, traces and the
case database go to `data/cases/`.
Budgets: 8 tool calls, 2 re-plans, 2 report drafts and `FINGUARD_AGENT_TIME_BUDGET` seconds
(default 90); past any of them the fixed fallback path writes the report and says so.
Exit criteria (Project Report v3.0): 100% evidence-policy compliance, 100% of numbers traceable, at
least 90% of claims cited. **The agents have been evaluated with the scripted test model only.** All
three criteria hold on the 20 cases (`reports/tables/phase4_agent_summary_scripted.json`). The scripted
model is deterministic and follows fixed plans, so this checks the pipeline (tools, evidence policy,
fallback, report), not an LLM. **No real-LLM evaluation has been run:** there is no
`phase4_agent_summary_<llm>.json`, and nothing in this repository measures the quality of reports written
by Groq or Ollama. The command for it is `python -m finguard.agents evaluate --llm groq --cases c01-c10`
(then `--resume`, for the free tier's daily quota). The scripted run used knowledge-base index
`e625b14c7e7c862f` (Phase 3 chunks with the E5 embedder and the cross-encoder, unpinned), which is not
the index served now; the same evaluation on the served `index_v2` is in
`reports/agents/index-9d8bd00bbca155fe/` (all criteria met). A run with a free local model (Ollama
qwen2.5:3b, `reports/tables/phase4_agent_summary_ollama.json`) ended on the fixed fallback for 16 of 20
cases: final reports meet the policy, but the model's own drafts do not show the 90% citation criterion.
Example reports, also written by the scripted model: `reports/cases_examples/`. Knowledge-base questions are scored against what the deployed retriever
returned (`outcome_follows_evidence`); where the retriever disagrees with a case label, the case is
listed under `retrieval_disagrees_with_label`: a knowledge-base (Phase 3) result that depends on the
embedder, re-ranker and threshold, not an agent error. Quick test run without the two slow tests on
the real data: `python -m pytest -q -k "not twenty_scripted and not retrieval_regression"`.

## Phase 3 results: knowledge base (frozen question set)

| Exit criterion | Target | Result |
| --- | --- | --- |
| Documents with registry and SHA-256 | 10-14 | 11 (8 published, 3 project) |
| Hit@5, 50 answerable questions | ≥ 0.80 | 0.80 (95% interval 0.67-0.89); development half 0.81, held-out half 0.78 |
| Unanswerable questions answered "not covered by the sources" | ≥ 8 of 10 | 9 of 10, while 16 of 50 answerable questions are also declined |

Retrieval here uses lexical models only (BM25; LSA as the dense fallback), because no embedding or
cross-encoder model could be downloaded in the build environment. Set `FINGUARD_EMBEDDER` and
`FINGUARD_RERANKER` to use neural ones. Full report: `reports/knowledge_base_report.md`.

## Phase E results: section labels and citations (frozen question set v2)

Phase 3 cited many retrieved passages under the wrong section (Visa 10.4 text under condition 10.3, FATF
Recommendation 10 under Recommendation 8, interpretive notes under Recommendation 40). The section-aware
parser and chunker v2 fix the labels; the Phase 3 index (chunker v1) and its tables are frozen and still
reproduce (`python -m finguard.rag verify-phase3`). Same frozen questions (62 answerable, 12 not), same
LSA embedder and lexical re-ranker, only the chunker differs:

| bm25 (variant chosen on the development half) | Phase 3 chunker (v1) | v2 | v2 minus v1, 95% interval |
| --- | --- | --- | --- |
| Hit@5 | 0.806 | 0.790 | -0.016 [-0.048, 0.000] |
| Hit@1 / MRR@10 | 0.500 / 0.619 | 0.516 / 0.629 | +0.016 / +0.009 (intervals include 0) |
| citation@1 (top passage cites the right section) | 0.339 | **0.597** | +0.258 [+0.145, +0.371] |
| Gold passages labelled with the right section | 32 of 58 (0.55) | **57 of 58 (0.98)** | |
| Abstention accuracy, test half | 0.714 | 0.686 | one more answerable question declined |

The LSA dense retriever loses Hit@5 on v2's smaller chunks (0.790 -> 0.742; hybrid_rerank 0.806 -> 0.758).
E5 and the cross-encoder could not be downloaded in the build environment and answer faithfulness needs
an LLM: both are run on a machine that has them (commands in "Knowledge base" below). Model revisions and
package versions are pinned in `corpus/retrieval_pins.json`. Every run is a new directory in
`reports/retrieval/` listed in `runs.json`. Full report: `reports/knowledge_base_phase_e.md`.

**Served index.** Since 16 December 2026 the `policy_search` tool (agents and API) serves `index_v2`
(`python -m finguard.rag serve --index-dir data/corpus/index_v2`, recorded in `corpus/serving_index.json`).
The scripted agent evaluation was run again on it: 20 cases, outcome accuracy 1.00, every exit criterion
met (`reports/agents/index-9d8bd00bbca155fe/`). The Phase 3 index in `data/corpus/index` stays frozen.

## Phase 2 results (test month, days 152-181, scored once)

| | LightGBM (main) | Logistic regression (strengthened baseline) |
| --- | --- | --- |
| PR-AUC (95% interval) | 0.580 (0.552-0.609, proxy-entity blocks) | 0.459 (0.440-0.477) |
| ROC-AUC | 0.907 | 0.868 |
| Precision / recall, top 1% of traffic | 89.2% / 25.5% | 84.2% / 24.0% |
| Precision / recall, top 5% of traffic | 43.7% / 62.4% | 35.2% / 50.3% |

Isotonic calibration brings test ECE from 0.0178 to 0.0041. Risk bands: High 90.1% fraud, Medium 30.7%,
Low 1.3%; High + Medium = 5.6% of traffic, 64.9% of fraud. Novelty flags are shown next to the score but add
nothing to it; Isolation Forest is not used (PR-AUC 0.117 alone). The model gate passed 11 of 11 checks and
the model is registered as `lgbm_numeric-v1`; promotion to champion is a human step. Full report:
`reports/model_report.md` (section 11 for the completion items).

## Deliverables

| Phase | Deliverable | Where |
| --- | --- | --- |
| 3 | Knowledge-base report | `reports/knowledge_base_report.md` |
| 3 | Corpus registry, project documents, frozen question set | `corpus/` |
| 3 | Retrieval service: parsing, chunking, BM25 / dense / hybrid / re-ranking, abstention, `policy_search` tool | `src/finguard/rag/` |
| 3 | Executed notebook, figures 27-28, tables `phase3_*` | `notebooks/10_knowledge_base.ipynb`, `reports/` |
| 2 | Model report (section 11: novelty flags, Isolation Forest, strengthened baseline, scorer, gate) | `reports/model_report.md` |
| 2 | Pipelines | `python -m finguard.phase2`, `python -m finguard.phase2b` |
| 2 | Scorer and entity store (what `fraud_score` / `explain_transaction` return) | `src/finguard/serving/` |
| 2 | Model gate and registry | `python -m finguard.gate`, `python -m finguard.registry`, `artifacts/registry.json` |
| 2 | Executed notebooks, figures 17-26, tables `phase2_*` | `notebooks/05…09_*.ipynb`, `reports/` |
| 2 | Model bundle (builder, model, calibrator, band thresholds) | `artifacts/phase2/model_bundle.pkl` + `artifacts/phase2/lgbm_numeric/model.txt` |
| 1 | Data-quality report, feature-engineering plan | `reports/data_quality_report.md`, `reports/feature_engineering_plan.md` |
| 1 | Executed notebooks, figures 01-16 | `notebooks/01…04_*.ipynb`, `reports/figures/` |
| 4 | Agents: tools, orchestrator, investigation and report agents, evidence policy, fallback, traces | `src/finguard/agents/`, `python -m finguard.agents` |
| 4 | 20 scripted cases, agent metrics, example reports | `cases/`, `reports/tables/phase4_*`, `reports/cases_examples/` |
| 5 | API and dashboard, container, CI/CD, release check | `src/finguard/api/`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`, `tools/release_check.py` |
| MLOps | Data contracts, MLflow tracking and registry, drift monitoring, DVC metrics and pipeline checks | `src/finguard/mlops/`, `dvc.yaml`, `params.yaml`, `reports/monitoring/`, `reports/metrics/` |
| 1-5 | Unit tests | `tests/` (136 tests; those needing the data, the artifacts, the index, the web packages or the MLOps libraries skip without them) |

| Notebook | Covers |
| --- | --- |
| 01_data_validation | checksums, schema, `id-01`/`id_01` fix, joins, duplicates, types, time, class imbalance, no customer ID |
| 02_eda_missingness_and_distributions | missingness blocks, fraud by segment, amount, identity, email, device, card |
| 03_eda_temporal_drift_leakage | time, drift, category novelty, single-feature signal, redundancy, proxy entity, leakage register |
| 04_feature_inventory_and_plan | per-column inventory, engineered-feature specification, Phase 2 checklist |
| 05_split_features_baseline | time split, leakage guards re-checked on the real data, feature set, logistic-regression baseline |
| 06_lightgbm_calibration_bands | model choice on validation, test results with bootstrap intervals, isotonic calibration, risk bands, model bundle |
| 07_explanations | TreeSHAP reason families, reason cards, stability across 5 retrains |
| 08_robustness_and_scorecard | new vs known proxy entities, 30-day label delay, ablation without entity features, weekly performance, scorecard |
| 09_phase2_additions | novelty flags, Isolation Forest, the baseline gap, the scorer (online = batch), gate and registry |
| 10_knowledge_base | corpus, chunks, frozen questions, evaluation runs, retrieval variants, abstention, `policy_search` |

## What is stored where

| Where | What |
| --- | --- |
| **Git** | Code, tests, notebooks with their outputs, `dvc.yaml`, `params.yaml`, `requirements-lock.txt`; `reports/` (tables, figures, reports, case examples); `reports/audit/environment.json` and, once created, `reports/audit/baseline_manifest.json`; in `artifacts/`: `registry.json` and, per stage, `info.json`, `columns.json`, `lr/coefficients.csv`, `selection.json`, `gate_report.json`, the logs; the corpus registry, frozen questions and project documents |
| **Git, since Phase A** | `artifacts/fingerprints/<stage>.json`: per stage run, its run ID, configuration, upstream and code hashes, output hashes and library versions (see [Stage fingerprints](#stage-fingerprints-and-run-ids)) |
| **Git-ignored, local only** | The Kaggle CSVs (`data/raw/`, never redistributed); the interim tables (`data/interim/`); the feature caches (`data/processed/`, rebuilt in minutes); every model file, prediction file and pickle under `artifacts/` (`model.txt`, `preds.npz`, `model_bundle.pkl`, `model_bundle_check.pkl`, `shap/families.pkl`); the downloaded PDFs and the index (`data/corpus/`); `mlflow.db`, `mlruns/`; Evidently HTML reports |
| **DVC** | After `python -m finguard.mlops pipeline --commit`: hashes of every stage's inputs and outputs in `dvc.lock` (in Git), and copies of the cached outputs (interim tables, model files, predictions, bundles, SHAP families, index, drift reports) in `.dvc/cache/` on this machine. The feature caches are declared `cache: false`, and the raw CSVs are recorded only as hashed inputs. **No default remote is configured**: a clone gets `dvc.lock` but no cached file until a remote is added and pushed (see [DVC remote](#dvc-remote)) |
| **Intentionally external** | The Kaggle CSVs (licence: each user downloads them; MD5s in `config.py`); the corpus PDFs (`corpus/registry.json` lists each source and its SHA-256); Hugging Face model weights (downloaded by sentence-transformers on first use); LLM API keys (`.env`, never committed) |

A fresh clone therefore holds every stage's `info.json` but **no model, prediction or bundle**. A stage
is skipped only when its fingerprint says it is up to date (next section), so on a clone the stages run
instead of reporting "done already". `--force` (`python -m finguard.phase2 --force`, or `--stage NAME
--force`) recomputes a stage even when it is complete. A stage that reruns rewrites its own `info.json`
(timings change even when results do not); `python -m finguard.baseline check` shows which files moved.

## Stage fingerprints and run IDs

Every stage of `finguard.phase2`, `finguard.phase2b` and `finguard.phase2_eval` writes
`artifacts/fingerprints/<stage>.json` when it finishes (`src/finguard/fingerprint.py`): a run ID
(`lgbm_numeric-20261215T141740-1a2b3c4d`), the full configuration (LightGBM parameters with defaults filled
in, seed, boosting rounds, split windows, input columns by count and hash), the SHA-256 of each upstream
input, of each output, and of every `finguard` module its computation imports, plus the library versions.
A stage is skipped only when all of these hold; otherwise it reruns:

| Rerun when | Checked by |
| --- | --- |
| an output is missing, empty or unreadable | `stage_outputs.problems` (structure, required keys, matching lengths) |
| an output's bytes differ from the recorded SHA-256 | integrity (truncated, edited or replaced files) |
| the configuration changed | canonical JSON hash of the stage's settings |
| an upstream input changed | SHA-256 per input file; a feature cache by the hashes its own stage recorded |
| the code changed | SHA-256 of the modules the computation imports (orchestration in `phase2.py` is left to DVC) |

**Protected outputs.** When a rerun would overwrite a file listed in `reports/audit/baseline_manifest.json`,
the stage stops with exit code 2 and names the file instead. Run the new configuration as an experiment
with its own run ID, restore the file, or pass `--force` to overwrite it deliberately. Outputs from before
Phase A have no fingerprint: they are accepted when they match the manifest byte for byte, and `--adopt`
records their fingerprints without running anything. A missing protected output also stops the stage
(`dvc checkout` or `tools/restore_baseline.py` restores it), except in reproduction mode
(`FINGUARD_REPRODUCE=1`, for a clean clone). The serving bundle is never overwritten by any stage.

```bash
python -m finguard.phase2 --status            # what each stage would do (skip / RUN / BLOCKED) and why
python -m finguard.phase2 --adopt             # record fingerprints for existing outputs; runs nothing
python -m finguard.phase2b --adopt
python -m finguard.phase2_eval --stage all --adopt
```

The model-stage outputs are declared `persist: true` in `dvc.yaml`, so `dvc repro` never deletes them
before a stage runs: the stage's own check decides. Library versions are recorded, not compared; a
different LightGBM build shows up in `python -m finguard.baseline environment --compare`.

## Environment

`requirements-lock.txt` pins the environment that retrained the champion `lgbm_numeric-v1` byte for byte
(model SHA-256 `47eb7cf3...`): Python 3.13.18, LightGBM 4.6.0, pandas 3.0.5, numpy 2.5.3, scikit-learn
1.9.1, scipy 1.18.1, LightGBM with 2 threads (`FINGUARD_THREADS`, default 2). `reports/audit/environment.json`
records the same environment with the LightGBM parameters, seeds, boosting rounds and split windows.
Install it into a **new** virtual environment; an existing one is never upgraded or downgraded by these steps:

```bash
python -m venv .venv-locked && source .venv-locked/bin/activate     # Windows: .venv-locked\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
python -m finguard.baseline environment --compare    # "ENVIRONMENT OK", or the packages that differ
```

The first lock was captured where LightGBM, pandera, MLflow, Evidently and FastAPI came from source
checkouts of the same release tags. On 2026-12-15 the same versions installed from the **PyPI wheels**
(Python 3.13.18, Linux, 2 threads) retrained `lgbm_numeric` to the same SHA-256 `47eb7cf3...`, and every
LightGBM figure of `phase2_results.json` came out identical (see [Known reproducibility limits](#known-reproducibility-limits)
for what did not). pyarrow was not installed, so the interim tables were stored as pickle; with pyarrow
they are Parquet. `reports/audit/environment.json` also records every seed (LightGBM, retrains, SHAP sample,
bootstrap) and the retrieval setup: sentence-transformers and tokenizer versions, embedding and re-ranker
model names and revisions (reported as unpinned until Phase E pins them), chunking and fusion settings.

### Known reproducibility limits

| What | Status | Why, and what to use instead |
| --- | --- | --- |
| `lgbm_numeric/model.txt` (champion) | identical bytes | deterministic LightGBM, 2 threads, same versions |
| LightGBM metrics, calibration (Brier, ECE), bands, notebook 08 entity groups | identical values | computed from the identical model |
| `lr/` logistic regression | **not identical**: test PR-AUC 0.4199 rebuilt vs 0.4194 delivered | lbfgs stops at `tol=1e-4`; the C grid is a near-tie on validation (0.44815 at C=0.01 vs 0.44805 at C=0.03 originally, 0.44815 vs 0.44865 rebuilt), so a 5e-4 numerical difference picks another C. The delivered `lr/` stays the baseline; a tighter-tolerance LR is a Phase B experiment |
| `info.json` files | differ in `seconds` | training time; every other field identical |
| `preds.npz` | file bytes may differ | the arrays and every metric from them are what to compare (`tools/compare_models.py`); compression output depends on the zlib build |

## Reproduce from a clean clone

Through DVC (the stages run in dependency order; the model outputs are `persist: true`, and
`FINGUARD_REPRODUCE=1` lets the stages rebuild baseline files that the committed manifest lists but a
clone does not have):

```bash
git clone https://github.com/Emgam/finguard.git && cd finguard     # then check out the branch to reproduce
# environment: the four commands of "Environment" above
# put the five Kaggle CSVs in data/raw/  (see data/README.md)
FINGUARD_REPRODUCE=1 dvc repro calibrate lr          # ingest -> validate -> contracts -> features -> lgbm -> select -> calibrate, + LR
FINGUARD_REPRODUCE=1 dvc repro                        # everything else: retrains, gap, ablation, SHAP, notebooks, groups, KB, agents, monitoring
python -m finguard.baseline models                    # the rebuilt model file vs its registered SHA-256
python -m pytest -q
```

Windows `cmd`: `set FINGUARD_REPRODUCE=1` on its own line, then `dvc repro ...`. The calibrate stage writes the
serving bundle `artifacts/phase2/model_bundle.pkl` itself on a clone (notebook 06 only checks it). Measured on
2 CPU cores (2026-12-15, Phase A code, PyPI wheels): `dvc repro calibrate lr` took 31 minutes and retrained
`lgbm_numeric` to SHA-256 `47eb7cf3...`; the serving bundle it wrote matches notebook 06's calibration and
bands on every check (its pickle bytes differ from the delivered file, which a machine that has one keeps).
`groups` depends on `phase2_report` (notebooks 05-09), so it pulls in the 5 retrains, gap, ablation, SHAP and
the Phase 2 additions: about 2 more hours. Without DVC, the same steps by hand:

```bash
python -m finguard.data.ingest --check-md5       # data/interim/ + manifest; every MD5 must match the release
python -m finguard.data.validate                 # data-quality checks
python -m finguard.mlops contracts --stage data  # data contracts (Pandera)
python -m finguard.phase2                        # every Phase 2 stage incl. calibrate (writes model_bundle.pkl); ~2 h
python -m finguard.phase2b                       # Phase 2 additions
python -m finguard.phase2_eval --stage all       # P1 group evaluation and transaction-only variant
python tools/build_notebooks.py 05 06 07 08 09   # notebooks 05-09: tables and figures
python tools/run_notebooks.py notebooks/05_split_features_baseline.ipynb notebooks/06_lightgbm_calibration_bands.ipynb notebooks/07_explanations.ipynb notebooks/08_robustness_and_scorecard.ipynb notebooks/09_phase2_additions.ipynb
python -m finguard.mlops contracts --stage model
python -m finguard.baseline models
python -m finguard.gate --report artifacts/phase2/gate_report_rebuild.json   # leaves gate_report.json as delivered
python -m pytest -q
```

`make` users: `make install-locked data validate phase2 phase2b phase2-notebooks phase2b-notebook calibrate
contracts-model gate test` runs the same steps (`make gate` registers the model and rewrites
`gate_report.json`). The knowledge base, agents and API steps follow in the sections below.

## DVC remote

No default remote is committed: a remote is a storage location, usually with credentials, that belongs to
whoever runs the pipeline. Without one, `.dvc/cache` stays on the machine that ran the stages and a clone
has to retrain. Two options:

| Remote | Credentials | Commands |
| --- | --- | --- |
| A folder: second disk, NAS, network share, synced folder | none | `dvc remote add --local --default storage D:\finguard-dvc` then `dvc push`; on another machine with the same folder: `dvc pull` (or `make dvc-remote REMOTE=/path`) |
| Cloud object storage (S3, Azure Blob, Google Cloud Storage, Google Drive) | an account and its credentials, configured through the provider's own tools, never in the repository | `pip install "dvc[s3]"` (or `[azure]`, `[gs]`, `[gdrive]`), `dvc remote add --local --default storage s3://bucket/finguard`, `dvc push` |

`--local` writes the remote to `.dvc/config.local`, which Git ignores, so each machine keeps its own path.
Push everything with `dvc push` (no target): `dvc push <stage>` sends only that stage's own outputs. Checked on
2026-12-15: after `dvc repro calibrate lr` on one clone, `dvc push` (205 MB) to a folder, then a second clone
with `dvc pull`: `python -m finguard.phase2 --status` reported lgbm, select, calibrate and lr up to date (the
fingerprints come with Git), the feature caches were rebuilt in 30 seconds byte for byte, nothing retrained.
A remote holds the cached outputs listed in `dvc.lock`: interim tables, model files, predictions, bundles,
SHAP families, the knowledge-base index and the drift reports. It does **not** hold the Kaggle CSVs (inputs
only; each user downloads them under the competition rules), the feature caches (`cache: false`, rebuilt
in a minute) or `.env`. A cloud remote is not configured here because it needs an account.

## Baseline manifest

`reports/audit/baseline_manifest.json` records, once, the SHA-256 of every file under `artifacts/` and
`reports/tables/`, the test month's transaction IDs (85,430 IDs, one consecutive run 3492110-3577539, SHA-256
`c10a5ef7...` on the Kaggle release), the Git commit, and the model and dataset identifiers. It is written on
the machine that holds the artifacts and never overwritten (`--replace` keeps the old one under a dated name).

```bash
python -m finguard.baseline create     # once, before anything else writes to artifacts/ or reports/tables/
python -m finguard.baseline check      # exit 1 if a protected file changed or vanished, or the test IDs differ
```

The model gate adds the check "test-month transaction IDs unchanged (baseline manifest)" and fails without a manifest.

## Evaluation by group and the transaction-only variant (P1)

Two stages add evaluations on the existing test month (`src/finguard/phase2_eval.py`). They write new
files only; the selected model, its predictions and notebook 08's `phase2_entity_groups.csv` are only read.

```bash
python -m finguard.phase2_eval --stage groups --force   # about 1 minute, no training
python -m finguard.phase2_eval --stage variants         # trains one model, about 15-20 minutes on 2 cores
```

The code is in its own module so that `phase2.py`, `features/` and `evaluation/` stay unchanged: they are
dependencies of the recorded DVC stages that built the champion, and editing them would make `dvc status`
report those stages as changed (and `dvc repro` retrain the champion).

| Output (`reports/tables/`) | Content |
| --- | --- |
| `phase2_feature_groups.csv` | Each of the 473 inputs with its group (transaction, identity, entity, missingness) and whether computing it reads the identity table (`phase2_eval.py` · `feature_sources()`) |
| `phase2_identity_groups.csv` | Test metrics for transactions with and without an identity record, entity-block 95% intervals |
| `phase2_entity_groups_v2.csv` | Test metrics by proxy-entity status (`phase2_eval.py` · `entity_status()`): "never seen in training" is split into the entity's first transaction and entities with earlier transactions but no training label |
| `phase2_groups_check.json` | Checks: every input in one group, groups add up to the test month, notebook 08's four groups reproduced exactly |
| `phase2_variants.csv`, `.json` | The selected configuration retrained on the inputs that never read the identity table (`artifacts/phase2/variant_transaction_only/`), compared with the selected model on all test rows and with / without an identity record: PR-AUC of both, the paired difference with an entity-block interval |

Labels: entity status reads training-window labels only; test-month labels are used to evaluate, never to fit
or choose. The variant is compared with the selected model's predictions as they are on disk; when the variant
is trained in another environment than `requirements-lock.txt`, the comparison includes that difference too
(`phase2_variants.json` records the environment).

## Experiments against the baseline (Phase B)

`src/finguard/experiments.py` trains registered experiments with the baseline's split, seed and settings,
each under its own run ID (`artifacts/experiments/<run_id>/`: `config.json` written before training,
`columns.json`, `info.json`, `model.txt`, `preds.npz`, `evaluation.json`; never overwritten) and lists every
run in `reports/experiments/runs.csv`. The baseline is evaluated from its saved predictions, not retrained.

```bash
python -m finguard.experiments list                          # registered experiments and their latest run
python -m finguard.experiments run label_history_30d         # one run (about 3 minutes on 2 cores)
python -m finguard.experiments evaluate improvement          # metrics, groups, paired differences -> reports/experiments/
python -m finguard.experiments report                        # selection table and decision -> reports/experiments/selection.*
```

**Selection rule** (validation month only; the test month is reported, never used to choose): a candidate
replaces the baseline only if its validation PR-AUC is at least 0.005 higher and its validation PR-AUC on
rows whose entity was never seen in training is at most 0.005 lower.

Measured on 2026-12-15 (sandbox, pinned environment; test intervals: entity-block bootstrap, B = 1000):

| Experiment | Valid PR-AUC | Test PR-AUC [95% CI] | Test vs baseline [95% CI] | Qualifies |
| --- | --- | --- | --- | --- |
| baseline `lgbm_numeric-v1` | 0.6592 | 0.5805 [0.5516, 0.6090] | | |
| `label_history_30d`: + confirmed-fraud history of the entity, labels at least 30 days old | 0.7049 | 0.6475 [0.6195, 0.6766] | +0.067 [+0.052, +0.085] | yes |
| `label_history_60d`: same, labels at least 60 days old | 0.6841 | 0.6127 [0.5846, 0.6430] | +0.032 [+0.023, +0.042] | yes |
| `label_history_30d_aggregates`: both new feature sets | 0.7038 | 0.6461 | +0.066 | yes (lower than 30d alone) |
| `entity_aggregates`: causal amount, repeat, counter and card aggregates | 0.6548 | 0.5771 | -0.003 [-0.010, +0.003] | no |
| `transaction_only`: 404 transaction inputs | 0.6596 | 0.5661 | | not evaluated by the rule yet |

The label-history features use, for each transaction, only labels of the same proxy entity's EARLIER
transactions that are at least 30 (or 60) days old; a 30-day test month therefore never uses a test-month
label. They assume confirmed fraud reaches the system within that delay (chargebacks); with 60 days the
test month effectively sees training-window labels only. The gain is largest for the 8,949 test rows whose
entity was active in the validation month but not in training (PR-AUC 0.174 -> 0.428 with 30 days) and for
transactions without an identity record (0.351 -> 0.500). It also makes the model rely more on entity
history; for an entity's first transaction the change is +0.013 [+0.001, +0.026]. Not yet done: the batch
scorer and the API do not compute these features, so the experiment is a challenger, not the served model.

## Challenger: `lgbm_label_history_30d` (registered, not served)

The Phase B experiment `label_history_30d` is the registered **challenger**; the champion
`lgbm_numeric-v1` keeps serving and its files and alias are never touched by these steps.

```bash
python -m finguard.experiments run label_history_30d          # if there is no finished run yet
python -m finguard.experiments evaluate improvement            # evaluation.json used by the gates
python -m finguard.experiments report
python -m finguard.challenger package label_history_30d        # artifacts/challengers/label_history_30d/: model, bundle, manifest
python -m finguard.challenger register --requested-by "ROLE"   # registry entry + alias "challenger"
python -m finguard.batch init-history                          # once: label history store from the labelled period
python -m finguard.challenger verify                           # batch path: served features = trained features (test month)
python -m finguard.challenger enable-online                    # online path (the API's scorer), 500 transactions one at a time
python -m finguard.challenger shadow --transactions data/raw/test_transaction.csv --identity data/raw/test_identity.csv
python -m finguard.challenger gate                             # -> reports/challenger/label_history_30d/gate_report.json
```

How it is scored: `finguard.batch` computes its four label-history features from the history store plus
the batch. A transaction counts as fraud once fraud is confirmed: the ground-truth label of the labelled
period, or, for a later transaction, an analyst's latest `confirmed_fraud` decision in the case store
(`false_positive` counts as not fraud, `inconclusive` as nothing); only transactions at least 30 days older
than the scored one are used. Shadow scoring never appends to the history. The API exposes it read-only:
`GET /api/challenger` (registry entry, gate report, latest shadow run) and
`GET /api/challenger/transactions/{id}` (both models' scores from the shadow run); every request is
still scored by the champion. MLflow does not register it: the champion's pyfunc wrapper cannot compute
label-history features.

**Online serving.** The API's scorer serves whichever bundle the registry's champion points to: a packaged
model's own `bundle_file`, otherwise `artifacts/phase2/model_bundle.pkl`. Promotion and rollback therefore switch
the served model on the next API start without writing any bundle. For a label-history model the scorer computes
the four label inputs online with the same policy as `finguard.batch` (`enable-online` checks that 500 test-month
transactions scored one at a time reproduce the training predictions exactly, and records `serving.online` in the
registry; until then promotion refuses it). Two endpoints serve new data:

| Endpoint | What it does |
| --- | --- |
| `POST /api/score` | scores one transaction (Kaggle fields; TransactionID, TransactionDT, TransactionAmt required) with the served champion; entity and label history come from the history store (`python -m finguard.batch init-history`); the request is not appended |
| `POST /api/feedback` | records an analyst decision (`confirmed_fraud`, `false_positive`, `inconclusive`) on any transaction, including later ones, as a feedback case in the case store; kept apart from ground-truth labels |

A placeholder attestation is withdrawn with `python -m finguard.registry revoke MODEL_ID --check M1 --by NAME
--reason TEXT`; the attest and revoke events stay in the history.

Gates (thresholds fixed in `finguard.challenger.GATES` before the run; measured 2026-12-15 in the sandbox):

| Gate | Check | Result |
| --- | --- | --- |
| G1 | package files match manifest and registry | pass |
| G2 | served features = trained features: test month through the batch path vs the experiment's predictions | pass: max raw difference 0 over 85,430 rows |
| G3 | selection rule on the validation month | pass: 0.7049 (+0.0457); never seen in training 0.4113 (+0.0022) |
| G4 | test PR-AUC better than the champion (paired, entity blocks) | pass: +0.0670 [+0.0517, +0.0854] |
| G5 | no entity-status or identity group with >= 100 frauds significantly worse | pass: 7 groups |
| G6 | test calibration: ECE <= 0.01, Brier not above the champion's | pass: ECE 0.0034 (0.0041), Brier 0.0187 (0.0208) |
| G7 | test High share within 0.5-2% | pass: 0.93% |
| G8 | prediction latency not above the champion's | pass: 609 vs 4,364 ms per 10,000 rows |
| G9 | shadow run on the later unlabelled file: High share within 0.25-4% | pass: 0.80% vs 1.02% on 506,691 rows; same band 97.2% |
| G10 | online path (the API's scorer, one transaction at a time) = training features | pass: max raw difference 0 over 500 transactions, 183 ms each |
| M1 | confirmed fraud reaches the system within 30 days (operations) | **open**: needs the operations team |

Promotion is a separate step that needs the open check and a named approver
(`python -m finguard.registry promote lgbm_label_history_30d-v1 --alias champion --approved-by NAME`);
it was not run. Caveats, also in the package manifest and the registry entry: the gain rests on the 30-day
label delay (with 60 days it halves to +0.032); most of it is on entities with labelled history (first-ever
transaction +0.013 [+0.001, +0.026]); without label feedback after day 181 the features go stale on later
data, and the shadow run compares scores, not performance. The baseline check accepts the new registry
entries ("appended") because the champion's entry and alias are unchanged.

## Quick start (step by step)

```bash
python -m venv .venv && source .venv/bin/activate
make install                      # pip install -e ".[dev]"  (or `make install-locked` for the pinned versions)
# put the five Kaggle CSVs in data/raw/  (see data/README.md)
make data validate                # join, fix, checksum -> data/interim/; data-quality checks
make eda                          # Phase 1 notebooks 01-04
make phase2                       # Phase 2 pipeline (about 1.5-2 h on 2 CPU cores; resumable)
make phase2-notebooks             # Phase 2 notebooks 05-08 (read the pipeline outputs)
make phase2b gate                 # Phase 2 completion items; model gate and registration
make phase2b-notebook             # notebook 09
make test                         # unit tests
```

### Knowledge base

The published documents are copyrighted and not in the repository. Put the PDFs (downloaded from the URLs
in `corpus/registry.json`, any file names) in one folder, then:

```bash
python -m finguard.rag register-dir ~/Downloads/finguard-pdfs   # matched to the registry by SHA-256, copied in
make kb                           # chunker v2 -> data/corpus/index_v2/ (models from corpus/retrieval_pins.json)
make kb-eval                      # frozen question set v2 -> reports/retrieval/<run_id>/ (never overwritten)
make kb-serve                     # serve the evaluated index_v2 to policy_search (corpus/serving_index.json)
make kb-verify-phase3             # the Phase 3 index and tables, re-derived in a temporary folder
python -m finguard.rag search "Visa 10.4 compelling evidence"
```

The same through DVC: `dvc repro knowledge_base_v2` (the Phase 3 stages `knowledge_base`, `kb_report` and
`agents_scripted` are frozen). A file whose hash differs from the registry (a newer version, say) is not
matched; record it deliberately with `python -m finguard.rag register FILE --doc-id ID`, rebuild and
re-evaluate. After editing a project document in `corpus/docs/`, run `python -m finguard.rag rehash <doc_id>`.

Neural models, pinned. With `sentence-transformers` installed (`pip install -e ".[kb]"`) and huggingface.co
reachable, record the model revisions and package versions, then build and evaluate with them; the run
refuses to start if anything is unpinned or differs from the pins:

```bash
python -m finguard.rag pin        # E5 embedder + mMiniLM cross-encoder: commit SHAs, package versions
python -m finguard.rag build --chunker v2 --embedder pinned --index-dir data/corpus/index_v2 --require-pins
python -m finguard.rag evaluate --questions v2 --index-dir data/corpus/index_v2 --reranker pinned --require-pins
python -m finguard.rag compare <earlier run> <new run>
python -m finguard.rag answer-eval --run <run_id> --llm groq      # answer faithfulness and citations (needs an LLM)
```

Without `make` (Windows PowerShell), run the same Python commands the Makefile lists, for example
`python -m finguard.rag build --chunker v2 --embedder pinned --index-dir data/corpus/index_v2`.
Paths can be overridden with `FINGUARD_RAW_DIR`, `FINGUARD_INTERIM_DIR` and `FINGUARD_REPORTS_DIR`; LightGBM
threads with `FINGUARD_THREADS` (default 2).

## Layout

```
src/finguard/
  config.py               paths, checksums, time split
  split.py                time-split schemes (main, 30-day label delay) and their checks
  phase2.py, phase2b.py   Phase 2 pipelines, stage by stage (resumable; calibrate stage writes the check bundle)
  stage_outputs.py        when a stage counts as complete (every output exists and reads back)
  baseline.py             baseline manifest, test-month ID protection, environment lock and comparison
  gate.py, registry.py    model quality gate; file-based model registry (mirrored to MLflow when installed)
  data/                   schema, ingest (id-XX fix, join), validation
  eda/                    Phase 1 analysis helpers, visual style, figures 01-16
  features/normalize.py   browser / OS / device / email normalisers, amount decimals
  features/proxy_entity.py  proxy entity (NOT a customer), coverage, label purity, split overlap
  features/build.py       point-in-time feature builder (training-window statistics, causal entity features)
  features/novelty.py     explainable novelty flags (new device brand, first-day burst, amount above past max)
  features/inventory.py   rule-based per-column treatment table
  models/dataset.py       build / cache / load the feature matrix per split scheme
  models/linear.py        logistic-regression baseline and its preprocessing
  models/lgbm.py          LightGBM training, raw scores, TreeSHAP
  models/anomaly.py       Isolation Forest experiment
  models/calibration.py   isotonic calibration, risk bands, displayed probability
  serving/                entity store (online history) and the 0-100 scorer with reasons
  evaluation/metrics.py   ranking metrics, bootstrap (incl. entity blocks), paired difference, ECE
  evaluation/figures.py   figures 17-28
  explain/reasons.py      reason families, templates, stability
  rag/                    knowledge base: text, parse, chunk, index, retrieve, corpus, evaluate, tool, glossary,
                          pins (model revisions), answer (faithfulness)
  agents/                 Phase 4: tools, LLM clients, agents, prompts, evidence policy, graph, reports, evaluation
  api/                    Phase 5: service (endpoints, contract), app (FastAPI), worlds, client, static/dashboard.html
  mlops/                  contracts (Pandera), tracking + registry (MLflow), scorer_model (MLflow pyfunc), drift
                          (Evidently), metrics (DVC metric files), pipeline (dvc.yaml checks), CLI (python -m finguard.mlops)
corpus/                   registry.json, questions.jsonl (frozen), indicator_map.json, project documents in docs/
cases/                    the 20 scripted agent cases
tools/                    notebook build/run helpers, fallback test runner, release_check.py (every gate)
Dockerfile, docker-compose.yml, .github/workflows/ci.yml   Phase 5 container and CI
dvc.yaml, params.yaml     DVC pipeline (25 stages, 3 frozen) and the MLOps settings it tracks
requirements-lock.txt     the pinned environment that reproduced the champion
reports/audit/            environment.json (in Git); baseline_manifest.json (created on the machine with the artifacts)
artifacts/                Phase 2 outputs; in Git only registry.json and the small metadata files (see What is stored where)
```

## Notes on execution

The committed notebook outputs were produced with `tools/run_notebooks.py`, a small headless runner,
because the build environment had no Jupyter. The notebooks are standard `.ipynb` files and run unchanged
with `jupyter nbconvert --execute`.

LightGBM 4.6.0 was used with `deterministic=True` and 2 threads (the full environment is in
`requirements-lock.txt`); other versions or thread counts can shift results in the third decimal, and
`python -m finguard.baseline environment --compare` names the packages that differ. The knowledge-base index was built with the LSA fallback
(`FINGUARD_EMBEDDER=lsa`); a neural embedder gives a different index version and different results.
