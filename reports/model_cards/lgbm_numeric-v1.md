# Model card: `lgbm_numeric-v1` (champion)

Draft of 16 December 2026, written by hand from the files named in each section; nothing here is
computed anew. Short names used below:

| Short name | File |
| --- | --- |
| registry | `artifacts/registry.json` (entry `lgbm_numeric-v1`, aliases, history) |
| gate | `artifacts/phase2/gate_report.json` |
| results | `reports/tables/phase2_results.json` |
| split | `reports/tables/phase2_split.csv` |
| bands | `reports/tables/phase2_bands.csv` |
| entity groups | `reports/tables/phase2_entity_groups.csv`, `reports/tables/phase2_entity_groups_v2.csv` |
| identity groups | `reports/tables/phase2_identity_groups.csv` |
| variants | `reports/tables/phase2_variants.csv`, `reports/tables/phase2_model_comparison.csv` |
| challenger gate | `reports/challenger/label_history_30d/gate_report.json` |
| shadow | `reports/challenger/label_history_30d/shadow-label_history_30d-20261215T193933-63bdbc19/summary.json` |

## What it is

A LightGBM classifier with isotonic calibration and three risk bands that ranks card-not-present
transactions for fraud review. It is decision support: it orders and bands transactions for an
analyst and feeds the investigation agents. It does not decline transactions and does not decide
about a person.

| Field | Value | Source |
| --- | --- | --- |
| Model file | `artifacts/phase2/lgbm_numeric/model.txt`, SHA-256 `47eb7cf3125059f73717a5490050e865831fa3c4366581f75fcc4e070598eab9` | registry |
| Serving bundle | `artifacts/phase2/model_bundle.pkl`: feature builder, model, isotonic calibrator, band thresholds | README, Deliverables |
| Training data manifest | SHA-256 `6fe6f7dbfa28e0aa80fa6f8c76a09d126f294b6f3d0bb524d0a731187b7a2d12` | registry |
| Code | `src:b8264059eeec` | registry |
| Settings | binary objective, learning rate 0.05, 127 leaves, at least 100 rows per leaf, feature fraction 0.5, bagging fraction 0.8, L2 1.0, deterministic, 2 threads, seed 42; best iteration 2,638 | registry |
| Registered | 2026-10-29 14:08:02 | registry history |
| Champion since | 2026-11-08 12:48:30 (the approver field holds a placeholder, see Record notes) | registry history |

## Data

IEEE-CIS Fraud Detection (Kaggle): the transaction and identity tables. The data is not in the
repository and is not redistributed. Rows are split by day, and the test month was scored once (split):

| Part | Days | Rows | Frauds | Fraud rate |
| --- | --- | --- | --- | --- |
| Training | 0-120 | 417,559 | 14,721 | 3.53% |
| Validation | 121-151 | 87,551 | 2,948 | 3.37% |
| Test | 152-181 | 85,430 | 2,994 | 3.50% |

Kaggle's later file (days 212-394, 506,691 rows) has no labels (shadow).

## Inputs

473 inputs: 404 transaction, 36 identity, 8 proxy-entity and 25 missingness features
(`reports/tables/phase2_feature_groups.csv`). The proxy entity is card1 + addr1 + first-seen day: the
data has no customer identifier (README). Statistics are fitted on the 417,559 training rows only, and
no ID-like or time-like column is an input (gate).

## Performance on the test month (days 152-181)

| Measure | Value | Source |
| --- | --- | --- |
| PR-AUC | 0.580, entity-block 95% interval [0.552, 0.609] | registry; results, `block_bootstrap_ci95_lightgbm` |
| Fraud prevalence (PR-AUC of a random ranking) | 3.50% | registry |
| ROC-AUC | 0.907 [0.895, 0.918] | registry; results |
| Top 1% of scores: precision / recall | 0.892 / 0.255 | registry |
| Top 5% of scores: precision / recall | 0.437 / 0.624 | registry |
| Validation month: PR-AUC / ROC-AUC | 0.659 / 0.929 | registry |
| Logistic regression baseline / strengthened baseline | 0.419 / 0.459 | `reports/tables/phase2_test_metrics.csv`; gate |
| Five retrains with other seeds | 0.573-0.578 (the delivered seed 42 scored 0.580) | `reports/tables/phase2_seed_variance.csv` |

## Calibration and bands

The isotonic calibration and the band cut-offs are fitted on the validation month only. On the test
month, calibration lowers the Brier score from 0.0221 to 0.0208 and the ECE from 0.018 to 0.004
(results, `calibration`). The bands were set to 1% High, 4% Medium and 95% Low on validation; on the
test month (bands):

| Band | Share of rows | Fraud rate [95% interval] | Share of frauds |
| --- | --- | --- | --- |
| High | 0.93% | 90.1% [87.8%, 91.9%] | 23.9% |
| Medium | 4.69% | 30.7% [29.2%, 32.1%] | 41.0% |
| Low | 94.38% | 1.30% [1.23%, 1.39%] | 35.1% |

## Results by group (test month)

| Group | Share of rows | PR-AUC [95% interval] | Source |
| --- | --- | --- | --- |
| Entity never seen in training | 56.7% | 0.360 [0.332, 0.388] | entity groups |
| ... of which the entity's first transaction | 27.1% | 0.494 [0.449, 0.536] | entity groups (v2) |
| ... of which entities with earlier transactions | 29.6% | 0.276 [0.221, 0.334] | entity groups (v2) |
| Entity seen in training, no fraud label (37 frauds) | 31.8% | 0.008 | entity groups |
| Entity seen in training with a fraud label | 0.8% | 0.978 [0.970, 0.986] | entity groups |
| No entity key (card1, addr1 or D1 missing) | 10.7% | 0.752 [0.726, 0.776] | entity groups |
| With an identity record | 21.4% | 0.740 [0.716, 0.766] | identity groups |
| Without an identity record | 78.6% | 0.351 [0.271, 0.434] | identity groups |

Variants trained the same way (variants): transaction-only inputs 0.569, a difference of -0.012
[-0.019, -0.004]; without the proxy-entity features 0.576 (-0.004); trained on days 0-90 to mimic a
30-day label delay 0.527 (-0.054 [-0.062, -0.045]).

## Explanations

TreeSHAP reasons per transaction. The largest error between the SHAP values' sum and the score is
1.9e-9; the top three features are C13, TransactionAmt and D1n; the top-5 reason families overlap 0.91
across retrains (gate). Reasons explain the model's score, not the cause of a fraud. The anonymised
signal groups (V, C, D, M, id) have no disclosed meaning.

## Release gate

All 11 checks passed (gate): data quality (0 FAIL, 6 WARN), three leakage checks, the interval above the
strongest baseline, the champion check (passed with no champion registered at the time), two
calibration checks and three explainability checks.

## Monitoring

| Window | Result | Source |
| --- | --- | --- |
| Test month vs validation month | Stable: 1 of 15 monitored columns drifted; score PSI 0.010; alert share 5.6% (planned 5%); PR-AUC 0.580 vs 0.659 | `reports/monitoring/drift_test.summary.json` |
| Later file vs validation month | Input drift only: stable, 0 of 15 columns drifted; no score drift computed | `reports/monitoring/drift_later.summary.json` |
| Later file, shadow replay | Champion High 1.02%, Medium 4.25% of 506,691 rows; mean calibrated probability 0.035 | shadow |

The later file has no labels, so performance after day 181 is unknown.

## Known limits

1. **New entities.** PR-AUC is 0.360 on entities never seen in training, which are 57% of test rows,
   against 0.978 on entities with a fraud label in training (entity groups).
2. **No identity record.** PR-AUC is 0.351 without an identity record (79% of rows) against 0.740 with
   one (identity groups).
3. **Label delay.** Training used every label up to day 120. With a 30-day label delay the same recipe
   (days 0-90) reaches 0.527 instead of 0.580 (variants). In operations, recent labels are not there at
   training time.
4. **Proxy entity, not a customer.** All grouping uses card1 + addr1 + first-seen day.
5. **Labels.** Kaggle's `isFraud`, not analyst outcomes. No analyst decision has been recorded or read
   back.
6. **One labelled test month** (days 152-181). The later file is unlabelled.
7. **Investigation reports.** The agents were evaluated with the scripted test model only
   (`reports/tables/phase4_agent_summary_scripted.json`); there is no real-LLM evaluation. Their policy
   citations come from the served Phase 3 knowledge-base index, whose section labels are wrong for many
   passages (label accuracy 0.552). The fix (`index_v2`, 0.983) is built but not served
   (`reports/knowledge_base_phase_e.md`).

## Challenger: `lgbm_label_history_30d-v1` (registered, not promoted)

| Item | Value | Source |
| --- | --- | --- |
| What changes | Four label-history features of the proxy entity (`lab_known_txn`, `lab_known_fraud`, `lab_fraud_share`, `lab_days_since_fraud`) with a 30-day label delay; 477 inputs | registry |
| Test PR-AUC | 0.648 vs the champion's 0.580; paired difference +0.067 [+0.052, +0.085] (G4) | registry; challenger gate |
| Validation PR-AUC | 0.705 | registry |
| Gate | G1-G10 pass; manual check M1 (the 30-day label delay holds in operations) open | challenger gate |
| Shadow replay | High 0.80% vs the champion's 1.02%; Spearman 0.728; same band for 97.2% of rows | shadow |

Caveats recorded with the registration (registry): with a 60-day delay the test gain halves (+0.032);
on an entity's first-ever transaction the gain is +0.013 [+0.001, +0.026]; scoring needs confirmed
fraud labels; without label feedback after day 181 the features go stale on the later file, so the
test-month gain cannot be assumed there.

It stays unpromoted on purpose until operations confirm M1 in writing. It was promoted by mistake on
2026-12-15 at 19:51:34 and rolled back at 20:14:18; a placeholder M1 attestation was revoked at
21:05:59 (registry history).

## Record notes

- The champion's promotion on 2026-11-08 lists a placeholder approver ("Your Name"), and the mistaken
  challenger promotion on 2026-12-15 lists "Full name, role". The registry is append-only, so both
  entries stay as they are.
- The registry entry records the MLflow registration as skipped (`MLFLOW_TRACKING_URI` not set at
  registration).
