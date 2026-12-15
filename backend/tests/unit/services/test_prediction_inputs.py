from datetime import date
from types import SimpleNamespace

import pytest

from app.services.prediction_inputs import (
    RECORD_NUMERIC_FIELDS, InvalidPredictionInputs, build_prediction_inputs,
)


def fixtures():
    patient = SimpleNamespace(date_of_birth=date(1960, 1, 1), gender="female", education_years=0)
    record = SimpleNamespace(**{field: 1.0 for field in RECORD_NUMERIC_FIELDS}, apoe_e4_status=False)
    return patient, record


def test_preserves_valid_zero_and_false():
    patient, record = fixtures()
    record.mmse_score = 0
    data = build_prediction_inputs(patient, record, date(2025, 1, 1))
    assert data["education_years"] == 0
    assert data["mmse_score"] == 0
    assert data["apoe_e4_status"] is False
    assert data["gender"] == "female"


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), -1, 31])
def test_rejects_missing_or_invalid_score(value):
    patient, record = fixtures()
    record.mmse_score = value
    with pytest.raises(InvalidPredictionInputs) as error:
        build_prediction_inputs(patient, record)
    assert error.value.fields == ["mmse_score"]


def test_reports_fields_without_substituting_values():
    patient, record = fixtures()
    patient.education_years = None
    record.apoe_e4_status = None
    with pytest.raises(InvalidPredictionInputs) as error:
        build_prediction_inputs(patient, record)
    assert error.value.fields == ["apoe_e4_status", "education_years"]


def test_rejects_future_birth():
    patient, record = fixtures()
    patient.date_of_birth = date(2030, 1, 1)
    with pytest.raises(InvalidPredictionInputs) as error:
        build_prediction_inputs(patient, record, date(2025, 1, 1))
    assert error.value.fields == ["date_of_birth"]
