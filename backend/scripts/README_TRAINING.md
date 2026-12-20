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

## Synthetic data

`generate_synthetic_data_and_train.py` is for creating demonstration data
only. Synthetic data must not be used to claim model performance, clinical
validity, or to promote a checkpoint for patient care.

## Important limitations

- Training and held-out metrics are research evidence, not proof of clinical
  utility or regulatory clearance.
- Use consented, representative, appropriately governed cohorts and an
  independent external validation cohort before considering clinical use.
- Report calibration, subgroup performance, missingness, and dataset shift.
- A model checkpoint should not be used as a diagnosis or to make treatment
  decisions without prospective clinical validation and appropriate oversight.
