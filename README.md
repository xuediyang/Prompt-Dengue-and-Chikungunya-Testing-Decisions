# Dengue and chikungunya screening decision support

Research source code for the Shenzhen hospital and Futian primary-care analyses. The hospital phase restricts the 12361 extract to the 58-code roster. The primary-care phase compares local training, direct use and threshold adjustment of the hospital model, four transfer approaches, and score fusion.

## Analysis stages

| Folder | Role |
|---|---|
| `01_hospital_training` | Hospital data standardization, label and text cleaning, screening gates, validation splits, features, model selection and threshold evaluation. The numbered scripts retain the original order. They also include the original research pipeline's diagnosis-mapping and model-export utilities. |
| `02_futian_preprocessing` | Original Futian standardization, labelling, text cleaning and two-gate screening. These five scripts were retained from the earlier preprocessing run used by the final analysis. |
| `03_futian_baselines` | Patient-grouped evaluation frame and fold definitions, frozen hospital-score threshold adjustment, and local logistic regression. |
| `04_score_and_parameter_transfer` | Transfer feature preparation, local correction of the hospital score and hospital-coefficient anchoring. |
| `05_joint_and_domain_augmentation` | Source-weighted joint logistic regression and domain-augmented logistic regression. |
| `06_local_tree_models` | Local LightGBM and XGBoost and comparisons on the common held-out folds. |
| `07_published_rule_benchmarks` | Extraction and evaluation of fever-only, Daumas and Rio benchmark rules. |
| `08_paired_statistics` | Paired bootstrap comparisons and statistical checks. Run the benchmark scripts before the analyses that read their output. |
| `09_fusion_and_sensitivity_analyses` | Rank-based score fusion, exploratory training variants, and paired comparisons. The similarity-weighting script is retained to reproduce the original 33-test Holm family; it is not presented as a main-text model. |
| `10_manuscript_figures` | Source for the four v18 figures. Figure 3 uses aggregate outputs from stage 09; the Figure 1–2 source also contains the original Word update routine. The manuscript and generated figures are not distributed in this repository. |

Stages 03–06 share the same Futian folds. Local models provide baselines for the transfer comparisons; some final transfer and fusion analyses consume predictions produced by both the local and transfer branches. The directory numbers identify analysis stages rather than a single linear command.

## Environment and inputs

`requirements.txt` lists the versions installed in the local verification environment (Python 3.13.9). It is not an independently reconstructed lockfile for every historical run.

This is a **source-code release**, not a standalone reproduction or clinical deployment package. The scripts use English paths for the source folders and retain study-specific names for restricted inputs and generated artifacts. Several depend on restricted input files and intermediate artifacts:

- Hospital training starts with the four roster-filtered workbooks `A92_PATIENTS_DETAIL3.xlsx`, `A92_PATIENTS_COMPARED_DETAIL3.xlsx`, `A97_PATIENTS_DETAIL3.xlsx` and `A97_PATIENTS_COMPARED_DETAIL3.xlsx` under `数据/version3数据`. The hospital scripts do not download or reconstruct those workbooks from raw notifications.
- The Futian preprocessing scripts expect the linked case workbook and the outpatient comparison CSV in an authorized data workspace. The fold-preparation and transfer scripts depend on the private, fixed Futian evaluation frame, candidate text and scores. The final reanalysis reused the original local folds and, where specified, predictions. Some scripts still refer to the earlier private workspace or model files to recreate or check that provenance.
- The benchmark feature extraction can reuse previously generated private inputs. The linkage audit requires the authorized original case workbook. Figure scripts preserve their original workspace assumptions and may need the aggregate output paths to be supplied locally.

The repository does not contain patient records, raw texts, linkage identifiers, encounter-level predictions, trained model binaries, credentials, internal configuration files, or generated analysis outputs. Run data-dependent steps only in an approved environment, and do not upload the files they produce. This research code has not been validated for clinical deployment.

## Checks without patient data

```sh
python "04_score_and_parameter_transfer/scripts/test_transfer.py"
python "05_joint_and_domain_augmentation/scripts/test_methods.py"
python "04_score_and_parameter_transfer/scripts/test_paired_bootstrap.py"
```

These tests use synthetic arrays; they test numerical logic, not clinical performance or full-pipeline reproduction.
