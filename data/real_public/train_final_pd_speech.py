"""Train the healthy-vs-Parkinson voice model on REAL data (UCI #470) with an honest protocol.

Protocol
  1. Split PEOPLE (not rows) once: 80% development, 20% final test (stratified, frozen seed).
  2. Choose between logistic regression and random forest by grouped 5-fold CV on development people only.
  3. Refit the winner on all development people; evaluate ONCE on the final-test people.
  4. Predictions are averaged over each person's 3 recordings (person-level decision).
  5. 95% CI by bootstrapping test people. `gender` is NOT a feature (it is confounded with class).

Outputs (next to this file): models/pd_speech_model.joblib, final_pd_speech_metrics.json
Research prototype only - not a diagnostic tool.

Run:  python data/real_public/train_final_pd_speech.py
"""
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from load_real_public import load_pd_speech  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42


def candidates():
    return {
        "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced")),
        "random_forest": lambda: RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1, class_weight="balanced"),
    }


def person_level(pids, y, proba):
    """Average recording probabilities per person."""
    import pandas as pd
    d = pd.DataFrame({"pid": pids.values, "y": y.values, "p": proba}).groupby("pid").agg(y=("y", "first"), p=("p", "mean"))
    return d["y"].to_numpy(), d["p"].to_numpy()


def main():
    df = load_pd_speech()
    feats = [c for c in df.columns if c not in {"label", "patient_id", "diagnosis", "data_source", "gender"}]
    X, y, g = df[feats], df["label"], df["patient_id"]

    # 1. person-level split, stratified by class (one label per person, so stratify on person labels)
    people = df.drop_duplicates("patient_id")[["patient_id", "label"]].reset_index(drop=True)
    rng = np.random.RandomState(SEED)
    test_ids = []
    for lab in (0, 1):
        ids = people[people.label == lab]["patient_id"].to_numpy()
        test_ids += list(rng.choice(ids, size=round(0.2 * len(ids)), replace=False))
    is_test = g.isin(test_ids)
    Xd, yd, gd = X[~is_test], y[~is_test], g[~is_test]
    Xt, yt, gt = X[is_test], y[is_test], g[is_test]
    assert not set(gd) & set(gt)

    # 2. model selection on development people only
    cv = {}
    for name, fn in candidates().items():
        aucs = []
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Xd, yd, gd):
            m = fn().fit(Xd.iloc[tr], yd.iloc[tr])
            ty, tp = person_level(gd.iloc[te], yd.iloc[te], m.predict_proba(Xd.iloc[te])[:, 1])
            aucs.append(roc_auc_score(ty, tp))
        cv[name] = float(np.mean(aucs))
    best = max(cv, key=cv.get)

    # 3. refit and evaluate once on the final-test people
    model = candidates()[best]().fit(Xd, yd)
    ty, tp = person_level(gt, yt, model.predict_proba(Xt)[:, 1])
    auc = roc_auc_score(ty, tp)
    pred = (tp >= 0.5).astype(int)
    tn, fp, fn_, tpos = confusion_matrix(ty, pred, labels=[0, 1]).ravel()
    boots = []
    for _ in range(2000):
        idx = rng.randint(0, len(ty), len(ty))
        if len(set(ty[idx])) == 2:
            boots.append(roc_auc_score(ty[idx], tp[idx]))
    metrics = {
        "dataset": "UCI #470 (real), recordings averaged per person",
        "development_people": int(gd.nunique()), "test_people": int(gt.nunique()),
        "test_healthy": int((ty == 0).sum()), "test_pd": int((ty == 1).sum()),
        "model_selection_grouped_cv_auc": cv, "selected_model": best,
        "test_auc": float(auc), "test_auc_95ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "threshold_0.5": {"sensitivity": float(tpos / (tpos + fn_)), "specificity": float(tn / (tn + fp)),
                          "tp": int(tpos), "fn": int(fn_), "tn": int(tn), "fp": int(fp)},
        "limitations": ["single clinic, sustained vowel /a/ only", "sex confounded with class (gender excluded)",
                        "tiny test set: CI is wide", "research prototype, not a diagnostic tool"],
    }
    (HERE / "models").mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": feats, "metrics": metrics}, HERE / "models" / "pd_speech_model.joblib")
    (HERE / "final_pd_speech_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
