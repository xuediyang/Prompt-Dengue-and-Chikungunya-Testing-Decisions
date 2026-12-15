# Decision support for dengue and chikungunya testing

Research code for the retrospective hospital and primary-care analyses in Shenzhen, China (manuscript v22, December 2026). The outcome is a linked case of either infection. The decision evaluated is whether to prompt testing for both infections, not which infection to diagnose.

## Study map

| Directory prefix | Purpose |
| --- | --- |
| 01–02 | Hospital and Futian cohort preparation, eligibility, text masking, symptom gates and source features |
| 03–06 | Fixed patient folds, local baselines, score correction, parameter anchoring, weighted joint logistic regression, domain augmentation and local tree models |
| 07–08 | Symptom-rule reconstructions and paired comparisons |
| 09–11 | Rank-based score fusion, forward evaluation, ablations and calendar sensitivity |
| 12 | Hospital chronological development, validation and held-out evaluation |
| 13–14 | Tree-based transfer and hospital model reuse |
| 15–16 | Site workload and complementary case capture |
| 17 | Hospital rule comparisons on the chronological test cohort |
| 18 | Cohort summaries, residual text checks, fusion plot and matched alert budgets |

**Which results to use.** For the main hospital results use 12 and 17, not the earlier two-way development estimates retained in 01 and the historical comparison scripts. The latter support baseline and transfer analyses. The hospital research cohort includes selected hospital, department and day combinations; it is not a census of visits.

For primary care, distinguish models trained only in Futian from models that use hospital information. Within each outer training set, inner predictions support tuning and threshold selection. Pool held-out predictions across the five outer folds. The July–November symptom-targeted analysis retains all eligible case encounters in the capture denominator. The June–November indicator is a separate input feature. Retrospective alerts are not observed test orders.

## Check the code without clinical records

Use a clean working copy and Python 3.13 (study environment: 3.13.9). Run from the repository root on a POSIX system.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_revision.py --plan
python -m unittest discover -s 04_score_and_parameter_transfer/scripts
python -m unittest discover -s 05_joint_and_domain_augmentation/scripts
```

The plan checks entry points, not data availability. The unit tests exercise selected numerical routines; they do not reproduce the clinical estimates.

## Restricted inputs

This repository contains **code only**. It does not distribute clinical records, linkage keys, patient-level fold assignments, trained models or individual predictions. Reproduction requires separate authorization from the relevant data custodians. Do not upload restricted files to GitHub, including in issues or logs.

Inside an approved analysis environment, prepare the following layout. Chinese names and column labels match the original data exports.

```text
inputs/
  hospitals/
    A92_PATIENTS_DETAIL3.xlsx
    A92_PATIENTS_COMPARED_DETAIL3.xlsx
    A97_PATIENTS_DETAIL3.xlsx
    A97_PATIENTS_COMPARED_DETAIL3.xlsx
  primary_care/
    福田社康2025年双热病例_手动删重.xlsx
    福田社康2025年双热对照.csv
  roster.xlsx
  1官方资料中的鉴别诊断疾病.txt
  fixed_folds.parquet
```

The hospital workbooks are already linked and restricted to the study roster. See the step 01 loaders in directories 01 and 02 for input schemas. The roster supplies institution codes. The text resource supports the historical mapping step.

The restricted fold reference must contain the original ordered rows with `row_index`, `patient_group`, `双热阳性`, `病种`, `年龄`, `就诊月份`, `建模候选`, the columns in `FEATURES` in 03's `analysis_core.py`, `outer` and `inner_0` through `inner_4`. The preparation script checks alignment and patient grouping before taking the assigned folds. The smaller output manifest alone is not a substitute. No prior predictions are needed.

## Run with authorized data

```sh
python run_revision.py
python 18_reporting/cohort.py
python 18_reporting/term_counts.py
python 18_reporting/plot.py
python 18_reporting/budget.py
```

### Matched alert budgets (Supplementary Data 1)

Run `18_reporting/budget.py` after the main analysis. It reads saved predictions and fold settings from directories 03, 05, 06, 09 and 10 without retraining. It checks the original alert and case counts before comparing rankings.

Within each held-out fold, the observed alert count of either the transfer–local blend or local XGBoost sets the budget for every strategy. The script selects the highest scores in that fold, breaking ties by input order. These post hoc budgets are not clinical thresholds. The analysis covers same-season July–November symptom targeting, not forward-time tests.

The output `18_reporting/budget.csv` contains aggregate counts by fold, budget anchor and method. Sum the five folds for each anchor and method before calculating sensitivity. The method labels are `XGB` (local XGBoost), `joint` (weighted joint logistic regression), `blend0` (zero hospital fitting weight) and `transfer` (transfer–local blend). Discordant case counts compare the transfer–local blend with each method.

The runner defines execution order; directory numbers are not a shell script. It writes logs and completion markers under `run_logs/` and skips completed steps on restart. Use a fresh working copy if inputs, code or assignments change. Keep assertions enabled. All generated outputs, including text intermediates and logs, must remain in the approved environment.

This is research software, not a clinical deployment package. The workstation interface is not part of this repository.
