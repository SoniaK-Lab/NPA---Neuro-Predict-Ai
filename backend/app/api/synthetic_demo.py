"""Authenticated synthetic-only model demonstration endpoints.

This router is deliberately isolated from clinical prediction persistence and is
disabled outside development/test environments.
"""
from functools import lru_cache
from pathlib import Path
from typing import Dict, Literal

import joblib
import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from ..core.config import settings
from ..core.security import get_current_user
from ..models.user import User

router = APIRouter(prefix="/synthetic-demo", tags=["Synthetic Demo"])

TASK_FILES = {
    "alzheimer": "alzheimer_synthetic_model.joblib",
    "parkinson": "parkinson_synthetic_model.joblib",
}
MODEL_DIR = Path(__file__).resolve().parents[3] / "data" / "real_public" / "models" / "synthetic"


class SyntheticDemoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: Dict[str, float] = Field(
        ..., description="Exact synthetic feature-name/value mapping from the demo dataset."
    )


class SyntheticDemoResponse(BaseModel):
    disease: Literal["alzheimer", "parkinson"]
    synthetic_class_probability: float
    model_type: Literal["synthetic_only"]
    clinical_use: Literal["prohibited"]
    notice: str


@lru_cache(maxsize=2)
def _load_artifact(disease: str):
    if disease not in TASK_FILES:
        raise ValueError("Unknown synthetic demo task")
    path = MODEL_DIR / TASK_FILES[disease]
    if not path.is_file():
        raise FileNotFoundError(f"Synthetic demo artifact missing: {path.name}")
    artifact = joblib.load(path)
    if artifact.get("data_type") != "synthetic_only" or artifact.get("clinical_use") != "prohibited":
        raise ValueError("Artifact is not explicitly marked synthetic-only")
    return artifact


@router.post("/{disease}", response_model=SyntheticDemoResponse)
async def predict_synthetic_demo(
    disease: Literal["alzheimer", "parkinson"],
    request: SyntheticDemoRequest,
    current_user: User = Depends(get_current_user),
):
    """Run an authenticated, non-patient, synthetic-only demonstration."""
    if settings.ENVIRONMENT not in {"development", "test"}:
        raise HTTPException(status_code=404, detail="Synthetic demo is disabled in this environment")

    try:
        artifact = _load_artifact(disease)
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Synthetic demo model is unavailable")
    except Exception:
        raise HTTPException(status_code=503, detail="Synthetic demo model could not be loaded")

    expected = artifact["features"]
    supplied = request.features
    if set(supplied) != set(expected):
        missing = sorted(set(expected) - set(supplied))
        extra = sorted(set(supplied) - set(expected))
        raise HTTPException(
            status_code=422,
            detail={"message": "Feature names must exactly match the synthetic model schema.",
                    "missing": missing, "extra": extra},
        )
    values = np.asarray([[supplied[name] for name in expected]], dtype=float)
    if not np.isfinite(values).all():
        raise HTTPException(status_code=422, detail="All feature values must be finite numbers")

    try:
        probability = float(artifact["model"].predict_proba(values)[0, 1])
    except Exception:
        raise HTTPException(status_code=422, detail="Synthetic feature vector could not be evaluated")

    return SyntheticDemoResponse(
        disease=disease,
        synthetic_class_probability=probability,
        model_type="synthetic_only",
        clinical_use="prohibited",
        notice=(
            "Generated-data demonstration only. This probability is not a disease risk, "
            "diagnosis, screening result, or clinical confidence and must not guide care."
        ),
    )
