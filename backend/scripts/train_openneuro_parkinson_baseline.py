"""Exploratory Parkinson's-vs-control baseline on OpenNeuro ds005892 demographics.

This deliberately does NOT claim to train on MRI. The public release's
participants.tsv provides age, sex, and diagnostic group; this script uses
only age and sex to establish a transparent, reproducible baseline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATASET_ID = "ds005892"
DATASET_DOI = "10.18112/openneuro.ds005892.v1.0.0"
DATASET_COMMIT = "7ed4a3b599f942c43308e9e8ef3249382b8bb2ea"
DATASET_URL = (
    "https://raw.githubusercontent.com/OpenNeuroDatasets/ds005892/"
    f"{DATASET_COMMIT}/participants.tsv"
)


def evaluate(input_tsv: Path, output_json: Path) -> dict:
    frame = pd.read_csv(input_tsv, sep="\t")
    required = {"participant_id", "group", "age", "sex"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"participants.tsv missing columns: {sorted(missing)}")

    frame = frame.loc[frame["group"].isin(["Control", "HC", "PD-NC", "PD-MCI"])].copy()
    frame["target_pd"] = frame["group"].isin(["PD-NC", "PD-MCI"]).astype(int)
    frame["age"] = pd.to_numeric(frame["age"], errors="coerce")
    frame["sex"] = frame["sex"].astype("string")

    if frame["participant_id"].duplicated().any():
        raise ValueError("Duplicate participant IDs detected")
    if frame["target_pd"].nunique() != 2 or frame["target_pd"].value_counts().min() < 5:
        raise ValueError("Need at least five participants in each target class")
    if frame[["age", "sex"]].isna().all(axis=None):
        raise ValueError("No usable demographic features found")

    features = frame[["age", "sex"]]
    target = frame["target_pd"]

    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric, ["age"]),
        ("categorical", categorical, ["sex"]),
    ])
    estimator = Pipeline([
        ("preprocess", preprocessor),
        ("classifier", LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=42
        )),
    ])

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probabilities = cross_val_predict(
        estimator, features, target, cv=folds, method="predict_proba"
    )[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(target, predictions, labels=[0, 1]).ravel()
    result = {
        "dataset": {
            "id": DATASET_ID,
            "doi": DATASET_DOI,
            "source": "OpenNeuro",
            "source_commit": DATASET_COMMIT,
            "participants_tsv": DATASET_URL,
            "license": "CC0",
            "citation": (
                "Kemp AS et al. Sequential patterning of dynamic brain states "
                "distinguish Parkinson's disease patients with mild cognitive "
                "impairments. NeuroImage: Clinical. 2025;46:103779."
            ),
        },
        "task": "Parkinson's disease (PD-NC or PD-MCI) vs healthy control",
        "input_modalities_used": ["age", "sex"],
        "mri_used": False,
        "features_used": ["age", "sex"],
        "validation": "5-fold stratified out-of-fold predictions",
        "random_seed": 42,
        "n_participants": int(len(frame)),
        "class_counts": {
            "control": int((target == 0).sum()),
            "parkinson": int((target == 1).sum()),
        },
        "metrics": {
            "accuracy": float(accuracy_score(target, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(target, predictions)),
            "precision": float(precision_score(target, predictions, zero_division=0)),
            "recall": float(recall_score(target, predictions, zero_division=0)),
            "f1": float(f1_score(target, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(target, probabilities)),
            "confusion_matrix": {
                "true_control": int(tn),
                "false_parkinson": int(fp),
                "missed_parkinson": int(fn),
                "true_parkinson": int(tp),
            },
        },
        "limitations": [
            "Exploratory demographic-only baseline; no MRI image or voxel features were used.",
            "Small single-site cohort; estimates are unstable and not externally validated.",
            "Age and sex may confound the association; results are not a diagnostic test.",
            "This dataset has no Alzheimer's cohort and cannot train an Alzheimer's target.",
            "Do not use this model for patient care or clinical decisions.",
        ],
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-tsv", type=Path, default=Path("data/openneuro/participants.tsv"))
    parser.add_argument("--output-json", type=Path, default=Path("artifacts/parkinson_demographic_baseline.json"))
    args = parser.parse_args()
    result = evaluate(args.input_tsv, args.output_json)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
