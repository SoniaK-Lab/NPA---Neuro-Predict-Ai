#!/usr/bin/env python3
"""Download and evaluate the real UCI Parkinson speech dataset.

The UCI dataset contains repeated speech recordings per participant. Evaluation
uses participant-grouped stratified folds to prevent recordings from the same
person appearing in both train and test folds. This is exploratory research,
not a diagnostic tool.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from ucimlrepo import fetch_ucirepo

OUT = Path("backend/artifacts/uci_parkinsons")
OUT.mkdir(parents=True, exist_ok=True)

def main() -> None:
    dataset = fetch_ucirepo(id=470)
    X = dataset.data.features.copy()
    y_frame = dataset.data.targets.copy()
    if y_frame.shape[1] != 1:
        raise ValueError(f"Expected one target column, got {list(y_frame.columns)}")
    y = pd.to_numeric(y_frame.iloc[:, 0], errors="raise").astype(int)

    # UCI describes three repeated recordings per participant. The identifier
    # is used only for grouping and is never passed to the estimator.
    id_candidates = [c for c in X.columns if str(c).strip().lower() in {"id", "subject_id", "participant_id"}]
    if not id_candidates:
        raise ValueError(
            "Participant ID column not found. Refusing random row-wise CV because "
            "the dataset contains repeated recordings per participant."
        )
    group_col = id_candidates[0]
    groups = X[group_col].astype(str)
    X = X.drop(columns=[group_col])
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    if y.nunique() != 2:
        raise ValueError(f"Expected binary labels, got {sorted(y.unique().tolist())}")
    if groups.nunique() < 5:
        raise ValueError("At least five unique participants are required for 5-fold CV.")

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42),
    )
    oof = np.full(len(y), np.nan, dtype=float)
    fold_rows = []
    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y, groups), start=1):
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        probabilities = model.predict_proba(X.iloc[test_idx])[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        oof[test_idx] = probabilities
        fold_rows.append({
            "fold": fold,
            "train_participants": int(groups.iloc[train_idx].nunique()),
            "test_participants": int(groups.iloc[test_idx].nunique()),
            "test_recordings": int(len(test_idx)),
            "accuracy": float(accuracy_score(y.iloc[test_idx], predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y.iloc[test_idx], predictions)),
            "f1": float(f1_score(y.iloc[test_idx], predictions, zero_division=0)),
        })

    if np.isnan(oof).any():
        raise RuntimeError("Some rows did not receive an out-of-fold prediction.")
    final_pred = (oof >= 0.5).astype(int)
    report = {
        "dataset": "UCI Parkinson's Disease Classification (ID 470)",
        "source": "https://doi.org/10.24432/C5MS4X",
        "license": "CC BY 4.0",
        "modality": "speech-derived acoustic features (not MRI)",
        "recordings": int(len(y)),
        "participants": int(groups.nunique()),
        "feature_count": int(X.shape[1]),
        "label_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "validation": "5-fold StratifiedGroupKFold; participant IDs held out by fold",
        "metrics_oof": {
            "accuracy": float(accuracy_score(y, final_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, final_pred)),
            "f1": float(f1_score(y, final_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, oof)),
        },
        "folds": fold_rows,
        "clinical_warning": (
            "Exploratory benchmark only. Not a medical device, not a diagnosis, "
            "and not evidence of MRI or Alzheimer's performance."
        ),
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
