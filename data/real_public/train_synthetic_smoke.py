"""Synthetic-only pipeline smoke training. Never use these models for clinical inference."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, confusion_matrix
import joblib

ROOT = Path(__file__).resolve().parent
SEED = 20261219
TASKS = {
    "alzheimer_synthetic": {
        "n": 1600, "features": 24, "informative": 10, "redundant": 4,
        "class_sep": 1.0, "flip_y": 0.04, "weights": [0.55, 0.45],
        "prefix": "synthetic_cognitive_imaging_feature"
    },
    "parkinson_synthetic": {
        "n": 1600, "features": 32, "informative": 12, "redundant": 5,
        "class_sep": 0.9, "flip_y": 0.05, "weights": [0.50, 0.50],
        "prefix": "synthetic_voice_motor_feature"
    },
}
out = ROOT / "synthetic"
models_dir = ROOT / "models" / "synthetic"
out.mkdir(exist_ok=True)
models_dir.mkdir(parents=True, exist_ok=True)
report = {
    "status": "SYNTHETIC_PIPELINE_SMOKE_TEST_ONLY",
    "seed": SEED,
    "warning": "All rows and labels are algorithmically generated. Metrics measure only recovery of the artificial data-generating pattern; they are not estimates of clinical performance and must not be used for diagnosis, screening, triage, treatment, or patient-care decisions.",
    "tasks": {}
}
for i, (task, cfg) in enumerate(TASKS.items()):
    X, y = make_classification(
        n_samples=cfg["n"], n_features=cfg["features"],
        n_informative=cfg["informative"], n_redundant=cfg["redundant"],
        n_repeated=0, n_clusters_per_class=2, class_sep=cfg["class_sep"],
        flip_y=cfg["flip_y"], weights=cfg["weights"],
        random_state=SEED + i
    )
    columns = [f'{cfg["prefix"]}_{j+1:02d}' for j in range(cfg["features"])]
    df = pd.DataFrame(X, columns=columns)
    df.insert(0, "synthetic_label", y)
    df.insert(0, "synthetic_record_id", [f"{task}_{j+1:05d}" for j in range(len(df))])
    df.to_csv(out / f"{task}_generated.csv", index=False)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED + i
    )
    candidates = {
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED)
        ),
        "extra_trees": make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2,
                                 class_weight="balanced", n_jobs=-1,
                                 random_state=SEED)
        )
    }
    scores = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)
        scores[name] = {
            "holdout_auc": float(roc_auc_score(y_test, probs)),
            "holdout_accuracy": float(accuracy_score(y_test, preds)),
            "holdout_balanced_accuracy": float(balanced_accuracy_score(y_test, preds)),
            "confusion_matrix_tn_fp_fn_tp": confusion_matrix(y_test, preds, labels=[0,1]).ravel().tolist()
        }
    winner = max(scores, key=lambda k: scores[k]["holdout_auc"])
    # Refit winner on generated rows only; artifact path explicitly marks it synthetic.
    candidates[winner].fit(X, y)
    artifact = models_dir / f"{task}_model.joblib"
    joblib.dump({
        "model": candidates[winner], "features": columns,
        "task": task, "data_type": "synthetic_only",
        "clinical_use": "prohibited",
        "metrics": scores[winner]
    }, artifact)
    report["tasks"][task] = {
        "n_samples": int(len(y)), "n_features": int(X.shape[1]),
        "positive_rate": float(np.mean(y)), "train_rows": int(len(y_train)),
        "holdout_rows": int(len(y_test)), "candidate_metrics": scores,
        "selected_for_smoke_test": winner, "artifact": str(artifact.relative_to(ROOT))
    }
(ROOT / "synthetic_training_metrics.json").write_text(
    json.dumps(report, indent=2), encoding="utf-8"
)
print(json.dumps(report, indent=2))
