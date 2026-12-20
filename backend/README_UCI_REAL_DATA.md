## Real Parkinson's speech dataset (no OpenNeuro account required)

The repository includes an optional GitHub Actions benchmark for the official
UCI Parkinson's Disease Classification dataset (ID 470). It is downloaded at
workflow runtime through the `ucimlrepo` client; patient-level data files are
not committed to this repository.

- Source: https://archive.ics.uci.edu/dataset/470/parkinson%2Bs%2Bdisease%2Bclassi
- DOI: https://doi.org/10.24432/C5MS4X
- License: CC BY 4.0 (cite the UCI dataset and its authors when reusing)
- Dataset: 756 speech recordings from 188 people with Parkinson's disease and
  64 healthy controls; three repeated phonations per participant are described
  by the dataset authors.
- Modality: speech-derived acoustic features, **not MRI**.

Run from GitHub: Actions → **UCI Parkinson real-data benchmark** → Run workflow.
No OpenNeuro account or API key is needed. The workflow downloads the dataset,
runs a 5-fold participant-grouped evaluation, and uploads aggregate metrics.

The participant identifier is used only to keep all recordings from one person
in the same fold and is excluded from model features. If the identifier is not
present in the downloaded table, the script fails closed rather than falling
back to leakage-prone random row splitting.

This is an exploratory benchmark only. It is not a diagnostic system and does
not establish MRI or Alzheimer's performance. The UCI Parkinson speech dataset
contains no Alzheimer's cohort and no MRI scans.
