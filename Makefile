PY ?= python
NB = notebooks/01_data_validation.ipynb notebooks/02_eda_missingness_and_distributions.ipynb \
     notebooks/03_eda_temporal_drift_leakage.ipynb notebooks/04_feature_inventory_and_plan.ipynb
NB2 = notebooks/05_split_features_baseline.ipynb notebooks/06_lightgbm_calibration_bands.ipynb \
      notebooks/07_explanations.ipynb notebooks/08_robustness_and_scorecard.ipynb
NB2B = notebooks/09_phase2_additions.ipynb
NB3 = notebooks/10_knowledge_base.ipynb
RUN_NB = $(shell command -v jupyter >/dev/null 2>&1 && echo "jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1" || echo "$(PY) tools/run_notebooks.py")

.PHONY: install data validate notebooks eda eda-fallback test all all-phase2 phase2 phase2-notebooks phase2-fallback phase2b phase2b-notebook gate glossary kb kb-eval kb-serve kb-verify-phase3 kb-notebook all-phase3 agents-eval agents-demo serve serve-demo demo release-check docker-up docker-demo install-mlops mlops-check contracts contracts-model drift track-sync mlflow-ui metrics pipeline dvc-dag dvc-repro install-locked baseline baseline-check env-lock env-check calibrate dvc-commit groups variants stage-status adopt reproduce dvc-remote

install:            ## editable install with dev tools
	$(PY) -m pip install -e ".[dev]"

install-locked:     ## the exact versions that reproduced the champion (use a NEW virtual environment)
	$(PY) -m pip install -r requirements-lock.txt
	$(PY) -m pip install -e . --no-deps

data:               ## raw CSVs -> joined, fixed tables in data/interim (+ checksums)
	$(PY) -m finguard.data.ingest --check-md5

validate:           ## data-quality checks and the data contracts (Pandera); exits 1 on any FAIL
	$(PY) -m finguard.data.validate
	$(PY) -m finguard.mlops contracts --stage data

notebooks:          ## regenerate .ipynb files from notebooks/src/*.py
	$(PY) tools/build_notebooks.py

eda:                ## execute Phase 1 notebooks 01-04 with Jupyter
	$(PY) tools/build_notebooks.py 01 02 03 04
	jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 $(NB)

eda-fallback:       ## same, without Jupyter
	$(PY) tools/build_notebooks.py 01 02 03 04
	$(PY) tools/run_notebooks.py $(NB)

phase2:             ## Phase 2 pipeline: features, LR, LightGBM, calibration check, retrains, label-delay, ablation, SHAP (resumable)
	$(PY) -m finguard.phase2

calibrate:          ## calibration + bands (validation month) -> model_bundle.pkl when absent (never overwritten), model_bundle_check.{pkl,json}
	$(PY) -m finguard.phase2 --stage calibrate --force

groups:             ## P1: input groups; test metrics by identity presence and proxy-entity status (saved predictions, no training)
	$(PY) -m finguard.phase2_eval --stage groups --force

variants:           ## P1: transaction-only LightGBM (same windows/settings) vs the selected model (about 15-20 min)
	$(PY) -m finguard.phase2_eval --stage variants

phase2-notebooks:   ## execute Phase 2 notebooks 05-08 (after `make phase2`)
	$(PY) tools/build_notebooks.py 05 06 07 08
	jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 $(NB2)

phase2-fallback:    ## same, without Jupyter
	$(PY) tools/build_notebooks.py 05 06 07 08
	$(PY) tools/run_notebooks.py $(NB2)

test:
	$(PY) -m pytest -q || $(PY) tools/run_tests.py

all: data validate eda test

all-phase2: phase2 phase2-notebooks test

phase2b:            ## Phase 2 additions: novelty flags, Isolation Forest, baseline check, strengthened baseline
	$(PY) -m finguard.phase2b

phase2b-notebook:   ## notebook 09 (after `make phase2b`); Jupyter if installed, else the headless runner
	$(PY) tools/build_notebooks.py 09
	$(RUN_NB) $(NB2B)

gate:               ## model quality gate (exit 1 blocks a release); registers the model with its report
	$(PY) -m finguard.gate --register

glossary:           ## regenerate the feature and reason-code glossary (a knowledge-base document)
	$(PY) -m finguard.rag.glossary

kb:                 ## parse, chunk (section-aware v2) and index -> data/corpus/index_v2 (models from corpus/retrieval_pins.json)
	$(PY) -m finguard.rag build --chunker v2 --embedder pinned --index-dir data/corpus/index_v2

kb-eval:            ## evaluate index_v2 on the frozen question set v2 -> reports/retrieval/<run_id>/
	$(PY) -m finguard.rag evaluate --questions v2 --index-dir data/corpus/index_v2 --reranker pinned

kb-serve:           ## serve the evaluated index_v2 to the policy_search tool (writes corpus/serving_index.json)
	$(PY) -m finguard.rag serve --index-dir data/corpus/index_v2

kb-verify-phase3:   ## rebuild the Phase 3 index in a temporary folder and compare with reports/tables (writes nothing)
	$(PY) -m finguard.rag verify-phase3

kb-notebook:        ## notebook 10 (Phase 3 tables; the DVC stage is frozen)
	$(PY) tools/build_notebooks.py 10
	$(RUN_NB) $(NB3)

all-phase3: kb kb-eval test


agents-eval:        ## Phase 4: the 20 scripted cases, orchestrated vs fallback (LLM from FINGUARD_LLM)
	$(PY) -m finguard.agents evaluate

agents-demo:        ## Phase 4: one investigation printed as a report
	$(PY) -m finguard.agents investigate "Investigate alert TX-3554656"

serve:              ## Phase 5: API + dashboard on http://127.0.0.1:8000 (real data, model and index)
	$(PY) -m finguard.api serve

serve-demo:         ## Phase 5: same, on the synthetic demo world (no data needed)
	$(PY) -m finguard.api serve --world synthetic --llm scripted

demo:               ## Phase 5 exit criterion: timed alert-to-report run against the running API (< 60 s)
	$(PY) -m finguard.api demo

release-check:      ## every gate on the real data: data, model, prompts, tests, deployment demo
	$(PY) tools/release_check.py

docker-up:          ## Phase 5: build and start the container (real world; mounts data/ and artifacts/)
	docker compose up --build -d

docker-demo:        ## Phase 5: the container on the synthetic world, as in CI
	FINGUARD_WORLD=synthetic FINGUARD_LLM=scripted FINGUARD_INSTALL_KB=false docker compose up --build -d --wait


# --------------------------------------------------------------------------- MLOps
install-mlops:      ## MLflow, Evidently, DVC (Pandera is a core dependency)
	$(PY) -m pip install -e ".[dev,api,mlops]"

mlops-check:        ## are the four tools installed, configured and working?
	$(PY) -m finguard.mlops check

contracts:          ## Pandera contracts: raw files, interim tables, feature matrix, model outputs
	$(PY) -m finguard.mlops contracts

contracts-model:    ## only the feature-matrix and model-output contracts (after phase2 + notebooks)
	$(PY) -m finguard.mlops contracts --stage model

drift:              ## Evidently drift reports (validation month vs test month and the later file)
	$(PY) -m finguard.mlops drift

track-sync:         ## record every saved result in MLflow (idempotent) and mirror the model registry
	$(PY) -m finguard.mlops track sync

mlflow-ui:          ## MLflow UI on http://127.0.0.1:5000
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

metrics:            ## flat metric files for `dvc metrics show`
	$(PY) -m finguard.mlops metrics

pipeline:           ## dvc.yaml checks; which stages already have their outputs (for `dvc commit`)
	$(PY) -m finguard.mlops pipeline

dvc-dag:            ## draw the pipeline
	dvc dag

dvc-repro:          ## rerun only the stages whose code, data or params changed
	dvc repro


# --------------------------------------------------------------------------- P0: baseline and environment
baseline:           ## write reports/audit/baseline_manifest.json (once; never overwrites)
	$(PY) -m finguard.baseline create

baseline-check:     ## protected files and test-month IDs vs the baseline; exit 1 on a change
	$(PY) -m finguard.baseline check

env-lock:           ## write requirements-lock.txt + reports/audit/environment.json from this environment
	$(PY) -m finguard.baseline environment

env-check:          ## installed versions vs requirements-lock.txt; exit 1 if a model-affecting package differs
	$(PY) -m finguard.baseline environment --compare

dvc-commit:         ## record the outputs present on this machine in dvc.lock (nothing recomputed), then dvc status
	$(PY) -m finguard.mlops pipeline --commit

stage-status:       ## what each Phase 2 stage would do (skip / RUN / BLOCKED) and why; runs nothing
	$(PY) -m finguard.phase2 --status

adopt:              ## record fingerprints for outputs that already exist (protected ones must match the manifest); runs nothing
	$(PY) -m finguard.phase2 --adopt
	$(PY) -m finguard.phase2b --adopt
	$(PY) -m finguard.phase2_eval --stage all --adopt

reproduce:          ## clean clone: rebuild the baseline outputs through DVC (FINGUARD_REPRODUCE=1)
	FINGUARD_REPRODUCE=1 dvc repro

dvc-remote:         ## add a folder DVC remote for this machine only (.dvc/config.local) and push: make dvc-remote REMOTE=/path
	@test -n "$(REMOTE)" || (echo "usage: make dvc-remote REMOTE=/path/to/folder" && exit 2)
	dvc remote add --local --default --force storage "$(REMOTE)"
	dvc push
