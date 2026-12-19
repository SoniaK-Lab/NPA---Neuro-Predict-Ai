# Real public datasets

Genuine patient-derived data, downloaded unmodified from public GitHub mirrors.
Nothing here is simulated. (Note: the older `data/simulated_adni_oasis/` folder and
`download_real_data.py` produce *ADNI/OASIS-inspired simulated* data, not real data.)

| Folder | Content | Size | Original source |
|---|---|---|---|
| `oasis2/` (CSV **not committed**, see `oasis2/README.md`) | OASIS-2 longitudinal MRI + clinical (Nondemented 190, Demented 146, Converted 37 visits) | 150 subjects, 373 visits | https://www.oasis-brains.org/ (Washington University ADRC); access requires accepting the OASIS Data Use Agreement |
| `pd_speech/pd_speech_features.csv` | **Healthy vs Parkinson**: 756 sustained-vowel recordings, 753 acoustic features | 252 people: 64 healthy, 188 PD (3 recordings each) | UCI #470, Sakar et al. 2019 (Istanbul University). GitHub copy: Sidra-41/Can-an-SVM-classify-... |
| `parkinsons_oxford/parkinsons.data` | **Healthy vs Parkinson**: 22 voice measures | 195 recordings, 32 subject codes (8 healthy, 24 PD) | UCI #174, Little et al. 2008. GitHub copy: ashishmahto767-alt/parkinsons-detection |
| `parkinsons_telemonitoring/parkinsons_updrs.csv` | Voice measures + motor/total UPDRS, early-stage PD | 42 patients, 5,875 recordings | UCI ML Repository "Parkinsons Telemonitoring" (Tsanas, Little et al.), CC BY 4.0. Mirror: pqrst/ParkinsonsDiseaseDataAnalysis |

## Licensing
- UCI #470 is described as CC BY 4.0 by a project that uses it, and UCI #174's license was not checked: confirm both on their UCI pages before redistributing or publishing.
- Telemonitoring: CC BY 4.0 (UCI) - committed here, cite Tsanas, Little, McSharry, Ramig (2009), IEEE Trans. Biomed. Eng.
- OASIS-2: requires the OASIS Data Use Agreement (request access, acknowledge OASIS in any publication, no re-identification). The CSV is git-ignored; each user must obtain it themselves.

## Healthy vs Parkinson (patient-level CV, no sex feature)
| Dataset / model | Grouped by person (honest) | Random row split (leaky) |
|---|---|---|
| UCI #470, logistic regression | AUC 0.80, balanced acc 0.71 | AUC 0.88, 0.79 |
| UCI #470, random forest | AUC 0.84, balanced acc 0.71 | AUC 0.96, 0.83 |
| UCI #174 (only 8 healthy people), logistic regression | AUC 0.82, balanced acc 0.68 | AUC 0.91, 0.79 |
| UCI #174, random forest | AUC 0.77, balanced acc 0.58 | AUC 0.96, 0.86 |

Caveats: in #470 sex is confounded with class (healthy group mostly women, PD group mostly men); a sex-only model already reaches AUC 0.61, so `gender` is excluded from features. #174 has only 8 healthy people, so its numbers are very noisy. Both are sustained-vowel voice data from one clinic each: no evidence of generalization to other sites.

## Baseline results (patient-level 5-fold CV, `train_real_public.py`, see `baseline_results.json`)
| Task | Honest (grouped by patient) | Naive random split (leaky) |
|---|---|---|
| OASIS-2 dementia vs control, demographics + brain volume | AUC 0.62, acc 0.61 | AUC 0.90, acc 0.83 |
| OASIS-2 + MMSE | AUC 0.80, acc 0.73 | AUC 0.93, acc 0.85 |
| Parkinson total UPDRS from voice/age/sex | MAE 11.1, R2 -0.93 (worse than predicting the mean: MAE 8.9) | MAE 2.2, R2 0.92 |

Takeaway: scores from random row splits are heavily inflated by repeated measures of the same person. CDR is excluded from OASIS features because the label is derived from it.

## Before you publish or train for real use
- The UCI files here came from third-party GitHub copies; counts and class balance were checked against their descriptions, but not byte-compared with the official archives (UCI is not reachable from this environment); verify against UCI if provenance matters.
- OASIS-2 has no amyloid/tau/dopamine columns and the Parkinson set has voice features only, so they cannot be merged feature-for-feature with the synthetic data.
- Split by `patient_id` (not by row) when validating: both sets have repeated measures per person.

Usage: `python data/real_public/load_real_public.py`
