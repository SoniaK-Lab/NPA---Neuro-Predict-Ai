"""Shared feature order and checkpoint-bound preprocessing for model training and inference."""
import hashlib
import json
from numbers import Real
from pathlib import Path
import numpy as np

CLINICAL_DEFAULTS = {
    "age": 0.0, "gender_encoded": 0.0, "education_years": 0.0,
    "mmse_score": 0.0, "moca_score": 0.0, "memory_score": 0.0,
    "attention_score": 0.0, "executive_function_score": 0.0,
    "amyloid_beta": 600.0, "tau_protein": 200.0, "dopamine_level": 100.0,
    "apoe_e4_status": 0.0, "hippocampal_volume": 3500.0,
    "cortical_thickness": 2.3, "ventricular_volume": 30000.0,
    "white_matter_hyperintensities": 2.0, "brain_volume_total": 1100000.0,
}
FEATURE_NAMES = tuple(CLINICAL_DEFAULTS) + tuple(f"imaging_feature_{i}" for i in range(32)) + ("padding_feature_0",)
DEFAULTS = {**CLINICAL_DEFAULTS, **{name: 0.0 for name in FEATURE_NAMES[len(CLINICAL_DEFAULTS):]}}


def _clinical_number(name, value):
    """Validate a scalar before it enters the model feature vector."""
    if name == "apoe_e4_status":
        if isinstance(value, (bool, np.bool_)):
            return float(value)
        if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and value in (0, 1):
            return float(value)
        raise ValueError("apoe_e4_status must be a boolean or 0/1")

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite non-negative number")
    numeric = float(value)
    if not np.isfinite(numeric) or numeric < 0:
        raise ValueError(f"{name} must be a finite non-negative number")

    limits = {
        "age": 130.0,
        "mmse_score": 30.0,
        "moca_score": 30.0,
        "memory_score": 100.0,
        "attention_score": 100.0,
        "executive_function_score": 100.0,
    }
    maximum = limits.get(name)
    if maximum is not None and numeric > maximum:
        raise ValueError(f"{name} must be between 0 and {maximum:g}")
    return numeric


def patient_vector(data):
    """Create the fixed-order feature vector, rejecting malformed clinical inputs."""
    values = dict(DEFAULTS)
    gender = data.get("gender")
    if gender not in (None, "male", "female"):
        raise ValueError("gender must be 'male' or 'female'")
    values["gender_encoded"] = float(gender == "male")

    for name in CLINICAL_DEFAULTS:
        if name == "gender_encoded" or data.get(name) is None:
            continue
        values[name] = _clinical_number(name, data[name])

    try:
        imaging = np.asarray(data.get("imaging_features", np.zeros(32)), dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("imaging_features must contain 32 finite numeric values") from exc
    if imaging.shape != (32,) or not np.isfinite(imaging).all():
        raise ValueError("imaging_features must contain 32 finite numeric values")
    for i, value in enumerate(imaging):
        values[f"imaging_feature_{i}"] = value

    result = np.asarray([values[name] for name in FEATURE_NAMES], dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Features must be finite")
    return result


def frame_matrix(frame):
    """Align CSV columns to the same fixed order used at inference."""
    import pandas as pd
    result = frame.copy()
    if "gender_encoded" not in result and "gender" in result:
        result["gender_encoded"] = (result["gender"] == "male").astype(float)
    cols = []
    for name in FEATURE_NAMES:
        if name in result and name != "padding_feature_0":
            col = pd.to_numeric(result[name], errors="raise").fillna(DEFAULTS[name])
        else:
            col = pd.Series(DEFAULTS[name], index=result.index)
        cols.append(col.to_numpy(dtype=np.float32))
    matrix = np.column_stack(cols)
    if not np.isfinite(matrix).all():
        raise ValueError("Training features must be finite")
    return matrix


def checkpoint_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preprocessing_path(path):
    return Path(path).with_suffix(".preprocessing.json")


def save_preprocessing(path, scaler):
    if scaler is None:
        raise ValueError("A fitted training scaler is required")
    payload = {"version": 1, "features": list(FEATURE_NAMES),
               "center": scaler.center_.tolist(), "scale": scaler.scale_.tolist(),
               "checkpoint_sha256": checkpoint_digest(path)}
    preprocessing_path(path).write_text(json.dumps(payload, allow_nan=False))


def load_preprocessing(path):
    payload = json.loads(preprocessing_path(path).read_text())
    if (payload.get("version") != 1 or payload.get("features") != list(FEATURE_NAMES)
            or payload.get("checkpoint_sha256") != checkpoint_digest(path)):
        raise ValueError("Checkpoint preprocessing schema or digest mismatch")
    center = np.asarray(payload["center"], dtype=np.float32)
    scale = np.asarray(payload["scale"], dtype=np.float32)
    if (center.shape != (len(FEATURE_NAMES),) or scale.shape != center.shape
            or not np.isfinite(center).all() or not np.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError("Invalid preprocessing parameters")
    return center, scale


def transform_vector(vector, parameters):
    center, scale = parameters
    result = (vector - center) / scale
    if not np.isfinite(result).all():
        raise ValueError("Non-finite transformed features")
    return result.astype(np.float32)


def fit_training_scaler(matrix, train_indices):
    from sklearn.preprocessing import RobustScaler
    scaler = RobustScaler().fit(matrix[train_indices])
    return scaler, scaler.transform(matrix)


def copy_checkpoint(source, destination):
    """Promote a checkpoint together with its verified preprocessing sidecar."""
    import shutil
    source, destination = Path(source), Path(destination)
    load_preprocessing(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() == destination.resolve():
        return
    shutil.copyfile(preprocessing_path(source), preprocessing_path(destination))
    shutil.copyfile(source, destination)
    load_preprocessing(destination)


def copy_checkpoint(source, destination):
    """Promote a checkpoint together with its verified preprocessing sidecar."""
    import shutil
    source, destination = Path(source), Path(destination)
    load_preprocessing(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() == destination.resolve():
        return
    shutil.copyfile(preprocessing_path(source), preprocessing_path(destination))
    shutil.copyfile(source, destination)
    load_preprocessing(destination)
