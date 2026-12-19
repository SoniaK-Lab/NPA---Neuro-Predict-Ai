# OASIS-2 (not included in this repo)

OASIS data are distributed under the OASIS Data Use Agreement, which requires you to request access
at https://www.oasis-brains.org/ and to acknowledge OASIS in any publication or presentation using it.
To avoid redistributing it from a public repository, the CSV is git-ignored.

To use it: request access, download the OASIS-2 demographics/clinical spreadsheet, save it as
`data/real_public/oasis2/oasis_longitudinal.csv` (columns: Subject ID, MRI ID, Group, Visit, MR Delay,
M/F, Hand, Age, EDUC, SES, MMSE, CDR, eTIV, nWBV, ASF), then run
`python data/real_public/train_real_public.py`.
Expected shape: 373 rows, 150 subjects.
