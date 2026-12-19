"""Baseline training/evaluation on the REAL public datasets with PATIENT-LEVEL splits.

Both datasets contain several rows per person, so a random row split leaks the same
person into train and test and inflates scores. This script reports both:
  * grouped CV (GroupKFold by patient_id)  <- the honest number
  * naive random KFold                      <- shown only to quantify the leakage

Run:  python data/real_public/train_real_public.py
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_real_public import load_oasis2, load_parkinsons_oxford, load_parkinsons_telemonitoring, load_pd_speech  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42
N_SPLITS = 5


def cv_classification(model_fn, X, y, groups, grouped=True):
    splitter = GroupKFold(n_splits=N_SPLITS) if grouped else KFold(N_SPLITS, shuffle=True, random_state=SEED)
    split_args = (X, y, groups) if grouped else (X, y)
    aucs, accs = [], []
    for tr, te in splitter.split(*split_args):
        m = model_fn().fit(X.iloc[tr], y.iloc[tr])
        p = m.predict_proba(X.iloc[te])[:, 1] if hasattr(m, "predict_proba") else m.predict(X.iloc[te])
        aucs.append(roc_auc_score(y.iloc[te], p) if y.iloc[te].nunique() > 1 else np.nan)
        accs.append(accuracy_score(y.iloc[te], m.predict(X.iloc[te])))
    return float(np.nanmean(aucs)), float(np.mean(accs))


def cv_regression(model_fn, X, y, groups, grouped=True):
    splitter = GroupKFold(n_splits=N_SPLITS) if grouped else KFold(N_SPLITS, shuffle=True, random_state=SEED)
    split_args = (X, y, groups) if grouped else (X, y)
    maes, r2s = [], []
    for tr, te in splitter.split(*split_args):
        m = model_fn().fit(X.iloc[tr], y.iloc[tr])
        p = m.predict(X.iloc[te])
        maes.append(mean_absolute_error(y.iloc[te], p))
        r2s.append(r2_score(y.iloc[te], p))
    return float(np.mean(maes)), float(np.mean(r2s))


def rf_clf():
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1))


def rf_reg():
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1))


def run_oasis(results):
    df = load_oasis2()
    df["sex"] = (df["gender"] == "male").astype(int)
    y, groups = df["label"], df["patient_id"]
    # CDR is excluded on purpose: the dementia label is defined from it (target leakage).
    feature_sets = {
        "demographics_and_brain_volume": ["age", "sex", "education_years", "ses", "etiv", "nwbv", "asf"],
        "plus_MMSE": ["age", "sex", "education_years", "ses", "etiv", "nwbv", "asf", "mmse_score"],
    }
    out = {"n_subjects": int(groups.nunique()), "n_rows": len(df), "positive_rate": float(y.mean())}
    for name, cols in feature_sets.items():
        X = df[cols]
        g_auc, g_acc = cv_classification(rf_clf, X, y, groups, grouped=True)
        r_auc, r_acc = cv_classification(rf_clf, X, y, groups, grouped=False)
        out[name] = {"grouped_auc": g_auc, "grouped_acc": g_acc, "random_split_auc": r_auc, "random_split_acc": r_acc}
    _, base_acc = cv_classification(lambda: DummyClassifier(strategy="prior"), df[["age"]], y, groups)
    out["majority_baseline_acc"] = base_acc
    results["oasis2_dementia_vs_control"] = out


def run_parkinsons(results):
    df = load_parkinsons_telemonitoring()
    voice = [c for c in df.columns if c not in
             {"patient_id", "motor_UPDRS", "total_UPDRS", "test_time", "diagnosis", "label", "data_source"}]
    X, y, groups = df[voice], df["total_UPDRS"], df["patient_id"]  # test_time dropped: it encodes disease progression
    g_mae, g_r2 = cv_regression(rf_reg, X, y, groups, grouped=True)
    r_mae, r_r2 = cv_regression(rf_reg, X, y, groups, grouped=False)
    b_mae, b_r2 = cv_regression(lambda: DummyRegressor(), X, y, groups, grouped=True)
    results["parkinsons_total_updrs_from_voice_age_sex"] = {
        "n_patients": int(groups.nunique()), "n_rows": len(df),
        "grouped": {"mae": g_mae, "r2": g_r2},
        "random_split": {"mae": r_mae, "r2": r_r2},
        "mean_predictor_baseline": {"mae": b_mae, "r2": b_r2},
    }


def cv_binary(model_fn, X, y, groups, grouped=True):
    """Healthy-vs-patient CV. Grouped = StratifiedGroupKFold by person (no person in train and test)."""
    if grouped:
        splits = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(X, y, groups)
    else:
        splits = StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED).split(X, y)
    aucs, bals = [], []
    for tr, te in splits:
        m = model_fn().fit(X.iloc[tr], y.iloc[tr])
        aucs.append(roc_auc_score(y.iloc[te], m.predict_proba(X.iloc[te])[:, 1]))
        bals.append(balanced_accuracy_score(y.iloc[te], m.predict(X.iloc[te])))
    return float(np.mean(aucs)), float(np.mean(bals))


def lr_clf():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced"))


def rf_bal():
    return RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1, class_weight="balanced")


def run_healthy_vs_pd(results):
    specs = [("pd_speech_uci470", load_pd_speech, "person"), ("parkinsons_oxford_uci174", load_parkinsons_oxford, "subject")]
    for name, loader, _ in specs:
        df = loader()
        y, groups = df["label"], df["patient_id"]
        drop = {"label", "patient_id", "diagnosis", "data_source"}
        feats = [c for c in df.columns if c not in drop]
        no_sex = [c for c in feats if c != "gender"]
        out = {"n_people": int(groups.nunique()), "n_recordings": len(df),
               "healthy_people": int(df[df.label == 0].patient_id.nunique()),
               "pd_people": int(df[df.label == 1].patient_id.nunique())}
        for mname, fn in [("logreg", lr_clf), ("random_forest", rf_bal)]:
            g_auc, g_bal = cv_binary(fn, df[no_sex], y, groups, grouped=True)
            r_auc, r_bal = cv_binary(fn, df[no_sex], y, groups, grouped=False)
            out[mname] = {"grouped_auc": g_auc, "grouped_balanced_acc": g_bal,
                          "random_split_auc": r_auc, "random_split_balanced_acc": r_bal}
        if "gender" in df.columns:  # sex alone: how much of the signal is just a sex imbalance?
            g_auc, g_bal = cv_binary(lr_clf, df[["gender"]], y, groups, grouped=True)
            out["sex_only_baseline"] = {"grouped_auc": g_auc, "grouped_balanced_acc": g_bal}
        results["healthy_vs_pd_" + name] = out


if __name__ == "__main__":
    results = {}
    if (Path(__file__).resolve().parent / "oasis2" / "oasis_longitudinal.csv").exists():
        run_oasis(results)
    else:
        print("OASIS-2 CSV not found (see data/real_public/oasis2/README.md); skipping OASIS.")
    run_parkinsons(results)
    run_healthy_vs_pd(results)
    out_path = Path(__file__).resolve().parent / "baseline_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
