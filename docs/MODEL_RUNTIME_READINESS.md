# Model runtime readiness

The prediction service does not silently use random weights or mock scores.
If no checkpoint is loaded, POST /api/v1/predictions/ returns HTTP 503 after
patient/record validation. The admin system health endpoint reports the model
state as `checkpoint_loaded`, `mock`, or `unavailable`.

For local development or automated tests only, set both
`ENVIRONMENT=development` (or `test`) and `ALLOW_MOCK_PREDICTIONS=true`
to opt into deterministic mock scores. Mock output is identified by its model
name and version. Staging and production do not permit this fallback.

The legacy confidence field measures score extremity, not calibrated clinical confidence.
A loaded checkpoint does not establish clinical validity. Model feature
ordering, preprocessing, missing-data behavior, external validation and
clinical authorization must be verified before clinical use. See
`docs/TRL5_READINESS.md` for outstanding evidence.

Focused tests from the backend directory

```sh
python -m pytest -c /dev/null --noconftest -q tests/unit/services/test_model_availability.py
```

Set a valid `SECRET_KEY` in the test environment as required by application
settings.
