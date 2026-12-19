# Synthetic Demo API

## Purpose and safety boundary

The synthetic demo API exists only to exercise model loading, request validation,
and inference wiring. It is not a disease-risk estimator and must never be used
for diagnosis, screening, triage, treatment, or patient-care decisions.

The endpoint is authenticated and is available only when
`ENVIRONMENT=development` or `ENVIRONMENT=test`. It is not a route for real
patient records and does not write predictions to the clinical database.

## Endpoints

- `POST /api/v1/synthetic-demo/alzheimer`
- `POST /api/v1/synthetic-demo/parkinson`

Both require a valid bearer token. The request body contains a `features`
object with the exact feature names and numeric values from the corresponding
generated CSV file. Extra, missing, or non-finite values are rejected.

Example shape (not a complete feature vector):

```json
{
  "features": {
    "synthetic_cognitive_imaging_feature_01": 0.12
  }
}
```

The actual endpoint requires every feature for the selected model. Use the
matching CSV header as the feature schema.

Responses contain `synthetic_class_probability`, `model_type=synthetic_only`,
`clinical_use=prohibited`, and a warning. The probability describes only the
artificial data-generating pattern. It is not calibrated clinical confidence.

## Artifacts

- `data/real_public/models/synthetic/alzheimer_synthetic_model.joblib`
- `data/real_public/models/synthetic/parkinson_synthetic_model.joblib`

The artifacts are loaded from a fixed repository path and must retain their
synthetic-only metadata. They are never registered as production models.
