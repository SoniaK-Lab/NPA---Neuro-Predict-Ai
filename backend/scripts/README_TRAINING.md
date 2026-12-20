# NeuroPredict-AI model training

## Research training pipeline

The maintained training CLI is:

```bash
cd backend
python scripts/train_model.py --csv-file data/your_labeled_cohort.csv
```

The CSV must contain the 50-feature clinical schema expected by
`app/services/feature_preprocessing.py`, plus both binary target columns:

- `alzheimer_label`: 0 or 1
- `parkinson_label`: 0 or 1

Both targets must contain positive and negative examples. Include a stable
`patient_id` column whenever patients have repeated visits; the trainer then
keeps all visits from one patient in the same split to reduce patient leakage.
Without patient IDs, the pipeline logs a warning and uses row-level splitting.

Example with explicit settings:

```bash
python scripts/train_model.py \
  --csv-file data/your_labeled_cohort.csv \
  --epochs 100 \
  --batch-size 32 \
  --learning-rate 0.0001 \
  --test-size 0.2 \
  --val-size 0.1 \
  --seed 42
```

The preprocessing scaler is fitted on the training partition only. The saved
checkpoint has a matching preprocessing sidecar whose feature schema and
SHA-256 checkpoint digest are checked at inference time. A held-out test
partition is evaluated after training, with subgroup metrics when age/gender
columns are present.

Use `--set-active` only after a research review:

```bash
python scripts/train_model.py --csv-file data/your_labeled_cohort.csv --set-active
```

This flag copies the checkpoint and its verified preprocessing sidecar to the
configured inference path. It is a technical promotion, not clinical approval.

## Synthetic demonstration

For a reproducible software demo, generate a synthetic CSV and optionally train:

```bash
cd backend
python scripts/generate_synthetic_data_and_train.py --samples 1000 --seed 42 --train
```

The generator creates both binary target columns, a unique synthetic
`patient_id` per row, and 32 engineered imaging-feature placeholders required
by the current 50-feature model. These are **not MRI-derived measurements**.
The resulting checkpoint and metrics are artificial demonstration artifacts.
Do not use synthetic results to claim model performance, clinical validity,
or to promote a checkpoint for patient care.

To generate the CSV without training, omit `--train`.

## Important limitations

- The current model consumes engineered 50-feature vectors, not raw MRI volumes.
- Training and held-out metrics on real data are research evidence, not proof of
  clinical utility or regulatory clearance.
- Use consented, representative, appropriately governed cohorts and an
  independent external validation cohort before considering clinical use.
- Report calibration, subgroup performance, missingness, and dataset shift.
- A model checkpoint should not be used as a diagnosis or to make treatment
  decisions without prospective clinical validation and appropriate oversight.


## OpenNeuro Parkinson MRI download and QC

The OpenNeuro ds005892 snapshot is a real, CC0-licensed BIDS MRI cohort
containing healthy controls, Parkinson's disease with normal cognition, and
Parkinson's disease with mild cognitive impairment. The public OpenNeuro S3
bucket supports anonymous read access, so this workflow does not require an
OpenNeuro API key.

Run **Actions → OpenNeuro Parkinson MRI download and QC → Run workflow**.
On success, download both artifacts:
- `openneuro-ds005892-real-mri-data`: the downloaded BIDS dataset (temporary
  GitHub artifact, retained for 14 days).
- `openneuro-parkinson-t1w-qc`: aggregate file-integrity/QC report.

The workflow uses `aws s3 sync --no-sign-request` against the official
OpenNeuro public S3 bucket, validates that every participant has a readable
T1w NIfTI image, and stores the dataset as an Actions artifact. It does not
commit MRI data to Git. Keep a controlled research copy in approved storage
after downloading the artifact; do not put participant-level data in source
control or public logs.

This cohort is small and single-study. It can support an exploratory
Parkinson's research pipeline, not the independent, adequately powered
external validation required for a TRL-5 claim. It contains no Alzheimer's
cohort. This workflow does not extract predictive imaging features or train a
classifier. The next modeling stage needs a documented preprocessing and
segmentation protocol, subject-level leakage-safe splits, and a separate
external validation cohort. Do not treat raw intensity summaries as clinical
biomarkers or use resulting research models for patient care.


The exploratory demographic baseline above uses only age and sex. It is not MRI
training. The OpenNeuro GitHub mirror stores large NIfTI files as git-annex
symlinks, so downloading the small GitHub metadata file alone does not provide
the MRI payloads.

A separate, manually triggered GitHub Actions workflow downloads the
OpenNeuro ds005892 snapshot through the OpenNeuro CLI/git-annex remote and
validates T1w NIfTI availability and basic image integrity:

1. Add an OpenNeuro API key as a repository Actions secret named
   `OPENNEURO_API_KEY`. Do not commit the key or put it in workflow inputs.
2. Open **Actions → OpenNeuro Parkinson MRI ingestion and QC → Run workflow**.
3. On success, download the `openneuro-parkinson-t1w-qc` artifact.

The QC artifact contains aggregate counts and image-header/sample integrity
summaries only. Raw MRI files and participant identifiers are not uploaded.
This workflow does **not** extract predictive imaging biomarkers or train a
classifier. The next modeling stage requires a documented neuroimaging
preprocessing/segmentation protocol, subject-level leakage-safe validation,
and an adequately powered cohort. Do not treat basic image statistics as
clinical biomarkers or use resulting research models for patient care.
