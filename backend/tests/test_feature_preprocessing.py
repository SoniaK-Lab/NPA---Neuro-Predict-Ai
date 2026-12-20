"""Regression tests for clinical feature-vector validation."""
import numpy as np
import pytest

from app.services.feature_preprocessing import FEATURE_NAMES, patient_vector


def test_patient_vector_preserves_feature_order_and_shape():
    vector = patient_vector({
        "age": 72,
        "gender": "male",
        "mmse_score": 25,
        "apoe_e4_status": True,
        "imaging_features": np.arange(32, dtype=np.float32),
    })

    assert vector.shape == (len(FEATURE_NAMES),)
    assert vector.dtype == np.float32
    assert vector[FEATURE_NAMES.index("gender_encoded")] == 1.0
    assert vector[FEATURE_NAMES.index("apoe_e4_status")] == 1.0
    assert vector[FEATURE_NAMES.index("imaging_feature_31")] == 31.0
    assert np.isfinite(vector).all()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("age", -1),
        ("age", 131),
        ("mmse_score", 31),
        ("moca_score", -0.1),
        ("memory_score", 101),
        ("tau_protein", float("nan")),
        ("dopamine_level", float("inf")),
        ("education_years", True),
        ("apoe_e4_status", 2),
    ],
)
def test_patient_vector_rejects_invalid_clinical_values(field, value):
    with pytest.raises(ValueError, match=field):
        patient_vector({field: value})


def test_patient_vector_rejects_unknown_gender():
    with pytest.raises(ValueError, match="gender"):
        patient_vector({"gender": "unknown"})


@pytest.mark.parametrize(
    "imaging",
    [
        [0.0] * 31,
        [0.0] * 33,
        [0.0] * 31 + [float("nan")],
        [0.0] * 31 + [float("inf")],
    ],
)
def test_patient_vector_rejects_invalid_imaging_arrays(imaging):
    with pytest.raises(ValueError, match="imaging_features"):
        patient_vector({"imaging_features": imaging})
