"""Exploratory AD-vs-control model on the real UBC/Zenodo release participant table.
One row per anonymized subject. Bipolar participants are excluded from this binary task.
This small cohort is for research pipeline validation only, not clinical use.
"""
import json
from pathlib import Path
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
import joblib

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "participants.tsv", sep="\t")
df = df[df["bipolar"] == 0].copy()
y = df["ad"].astype(int)
feature_cols = ["Age", "gender", "Glu", "Nitritos", "MDA", "IL1", "IL6",
                "TNF", "PGJ2", "PGE2", "BDNF", "NGF"]
X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=5000, class_weight="balanced", C=0.5)
)
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=20261219)
scores = cross_validate(model, X, y, cv=cv,
                        scoring={"auc": "roc_auc", "balanced_accuracy": "balanced_accuracy"},
                        n_jobs=1, return_train_score=False)
model.fit(X, y)
artifact = ROOT / "alzheimer_ubc_ad_vs_control_research_only.joblib"
joblib.dump({"model": model, "features": feature_cols,
             "data_type": "real_public_subject_level_tabular",
             "clinical_use": "prohibited",
             "task": "AD vs healthy controls; bipolar cases excluded"}, artifact)
report = {
    "dataset": "data-others/disease GitHub release ubc-ad_bd; participants.tsv",
    "source_doi": "10.5281/zenodo.3935636",
    "license": "CC BY 4.0",
    "task": "Alzheimer's disease vs healthy controls; bipolar participants excluded",
    "subjects_total_in_binary_task": int(len(df)),
    "ad_subjects": int((y == 1).sum()),
    "control_subjects": int((y == 0).sum()),
    "features": feature_cols,
    "validation": "Repeated stratified 5-fold CV, 10 repeats; internal exploratory estimate only",
    "mean_auc": float(scores["test_auc"].mean()),
    "std_auc": float(scores["test_auc"].std()),
    "mean_balanced_accuracy": float(scores["test_balanced_accuracy"].mean()),
    "std_balanced_accuracy": float(scores["test_balanced_accuracy"].std()),
    "warning": "Small single-release cohort; internal CV only; no external validation; demographic/biomarker confounding possible; not for diagnosis, screening, triage, treatment, or patient care.",
    "artifact": artifact.name
}
(ROOT / "alzheimer_ubc_tabular_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
