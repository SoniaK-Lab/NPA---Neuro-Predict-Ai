import json
import numpy as np
import pandas as pd
import pytest
from app.services.feature_preprocessing import (
    FEATURE_NAMES, patient_vector, frame_matrix, fit_training_scaler,
    save_preprocessing, load_preprocessing, transform_vector, preprocessing_path,
)
from app.services.ai_model_service import AIModelService


def test_training_and_inference_feature_order_match():
    imaging = np.arange(32, dtype=np.float32)
    patient = {"age": 60, "gender": "male", "mmse_score": 25, "imaging_features": imaging}
    frame = pd.DataFrame([{"age": 60, "gender": "male", "mmse_score": 25,
                           **{f"imaging_feature_{i}": v for i, v in enumerate(imaging)}}])
    assert len(FEATURE_NAMES) == 50
    np.testing.assert_array_equal(frame_matrix(frame)[0], patient_vector(patient))


def test_scaler_fits_only_training_rows_and_roundtrips(tmp_path):
    matrix = frame_matrix(pd.DataFrame({"age": [40, 60, 80, 190]}))
    scaler, transformed = fit_training_scaler(matrix, [0, 1, 2])
    assert scaler.center_[0] == 60
    assert transformed[1, 0] == 0
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"synthetic checkpoint")
    save_preprocessing(checkpoint, scaler)
    parameters = load_preprocessing(checkpoint)
    np.testing.assert_allclose(transform_vector(patient_vector({"age": 60}), parameters), transformed[1])


def test_checkpoint_and_schema_must_match(tmp_path):
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"first")
    scaler, _ = fit_training_scaler(frame_matrix(pd.DataFrame({"age":[40,60]})), [0,1])
    save_preprocessing(checkpoint, scaler)
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError):
        load_preprocessing(checkpoint)
    checkpoint.write_bytes(b"first")
    path = preprocessing_path(checkpoint)
    payload = json.loads(path.read_text())
    payload["features"][0] = "wrong"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_preprocessing(checkpoint)


def test_no_attention_is_invented():
    assert AIModelService()._compute_attention_scores({}) == {}
    assert AIModelService()._compute_attention_scores({"age": 1.0}) == {}


def test_invalid_imaging_rejected():
    with pytest.raises(ValueError):
        patient_vector({"imaging_features": [1, 2]})


def test_promote_checkpoint_with_sidecar(tmp_path):
    from app.services.feature_preprocessing import copy_checkpoint
    source, target = tmp_path / "source.pth", tmp_path / "live" / "model.pth"
    source.write_bytes(b"synthetic checkpoint")
    scaler, _ = fit_training_scaler(frame_matrix(pd.DataFrame({"age":[40,60]})), [0,1])
    save_preprocessing(source, scaler)
    copy_checkpoint(source, target)
    np.testing.assert_array_equal(load_preprocessing(source)[0], load_preprocessing(target)[0])
