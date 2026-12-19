# Real public datasets

Genuine patient-derived data, downloaded unmodified from public GitHub mirrors.
Nothing here is simulated. (Note: the older `data/simulated_adni_oasis/` folder and
`download_real_data.py` produce *ADNI/OASIS-inspired simulated* data, not real data.)

| Folder | Content | Size | Original source |
|---|---|---|---|
| `oasis2/` (CSV **not committed**, see `oasis2/README.md`) | OASIS-2 longitudinal MRI + clinical (Nondemented 190, Demented 146, Converted 37 visits) | 150 subjects, 373 visits | https://www.oasis-brains.org/ (Washington University ADRC); access requires accepting the OASIS Data Use Agreement |
| `parkinsons_telemonitoring/parkinsons_updrs.csv` | Voice measures + motor/total UPDRS, early-stage PD | 42 patients, 5,875 recordings | UCI ML Repository "Parkinsons Telemonitoring" (Tsanas, Little et al.), CC BY 4.0. Mirror: pqrst/ParkinsonsDiseaseDataAnalysis |

## Licensing
- Telemonitoring: CC BY 4.0 (UCI) - committed here, cite Tsanas, Little, McSharry, Ramig (2009), IEEE Trans. Biomed. Eng.
- OASIS-2: requires the OASIS Data Use Agreement (request access, acknowledge OASIS in any publication, no re-identification). The CSV is git-ignored; each user must obtain it themselves.

## Baseline results (patient-level 5-fold CV, `train_real_public.py`, see `baseline_results.json`)
| Task | Honest (grouped by patient) | Naive random split (leaky) |
|---|---|---|
| OASIS-2 dementia vs control, demographics + brain volume | AUC 0.62, acc 0.61 | AUC 0.90, acc 0.83 |
| OASIS-2 + MMSE | AUC 0.80, acc 0.73 | AUC 0.93, acc 0.85 |
| Parkinson total UPDRS from voice/age/sex | MAE 11.1, R2 -0.93 (worse than predicting the mean: MAE 8.9) | MAE 2.2, R2 0.92 |

Takeaway: scores from random row splits are heavily inflated by repeated measures of the same person. CDR is excluded from OASIS features because the label is derived from it.

## Before you publish or train for real use
- The telemonitoring CSV came from a third-party GitHub copy; verify against UCI if provenance matters.
- OASIS-2 has no amyloid/tau/dopamine columns and the Parkinson set has voice features only, so they cannot be merged feature-for-feature with the synthetic data.
- Split by `patient_id` (not by row) when validating: both sets have repeated measures per person.

Usage: `python data/real_public/load_real_public.py`
