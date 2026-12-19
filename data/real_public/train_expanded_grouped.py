"""Expanded grouped validation for Parkinson voice classification and severity regression."""
import json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, GroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score, mean_absolute_error, r2_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.svm import SVC
from sklearn.dummy import DummyRegressor
warnings.filterwarnings("ignore")
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from load_real_public import load_pd_speech, load_parkinsons_telemonitoring

SEED=42
df=load_pd_speech()
features=[c for c in df.columns if c not in {"label","patient_id","diagnosis","data_source","gender"}]
# Aggregate the three recordings into one independent row per participant.
person=df.groupby("patient_id").agg({**{c:"mean" for c in features},"label":"first"}).reset_index()
X=person[features]; y=person["label"]
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
models={
 "logistic_regression":make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(C=0.05,max_iter=4000,class_weight="balanced")),
 "rbf_svm":make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),SVC(C=1.0,gamma="scale",probability=True,class_weight="balanced",random_state=SEED)),
 "random_forest":make_pipeline(SimpleImputer(strategy="median"),RandomForestClassifier(n_estimators=500,min_samples_leaf=2,max_features="sqrt",class_weight="balanced",n_jobs=-1,random_state=SEED)),
 "extra_trees":make_pipeline(SimpleImputer(strategy="median"),ExtraTreesClassifier(n_estimators=500,min_samples_leaf=2,max_features="sqrt",class_weight="balanced",n_jobs=-1,random_state=SEED)),
 "hist_gradient_boosting":make_pipeline(SimpleImputer(strategy="median"),HistGradientBoostingClassifier(max_iter=150,learning_rate=0.05,l2_regularization=2,random_state=SEED))
}
classification={}
for name,model in models.items():
    prob=cross_val_predict(model,X,y,cv=cv,method="predict_proba",n_jobs=1)[:,1]
    pred=(prob>=0.5).astype(int)
    classification[name]={"grouped_person_level_auc":float(roc_auc_score(y,prob)),
                           "grouped_person_level_balanced_accuracy":float(balanced_accuracy_score(y,pred)),
                           "grouped_person_level_accuracy":float(accuracy_score(y,pred))}
# Refit only the best CV candidate on all available participants for a research artifact.
best=max(classification,key=lambda k:classification[k]["grouped_person_level_auc"])
models[best].fit(X,y)
import joblib
(HERE/"models").mkdir(exist_ok=True)
joblib.dump({"model":models[best],"features":features,"aggregation":"mean of recordings per person",
             "validation":"5-fold stratified CV on unique participants","metrics":classification[best]},
            HERE/"models"/"pd_speech_grouped_cv_model.joblib")

# Severity: use patient-grouped folds on 42 telemonitoring participants.
tel=load_parkinsons_telemonitoring()
drop={"patient_id","motor_UPDRS","total_UPDRS","test_time","diagnosis","label","data_source"}
vf=[c for c in tel.columns if c not in drop]
Xt=tel[vf]; yt=tel["total_UPDRS"]; groups=tel["patient_id"]
regressors={
 "extra_trees":ExtraTreesRegressor(n_estimators=300,min_samples_leaf=3,max_features=0.8,n_jobs=-1,random_state=SEED),
 "random_forest":RandomForestRegressor(n_estimators=300,min_samples_leaf=3,max_features=0.8,n_jobs=-1,random_state=SEED),
 "hist_gradient_boosting":HistGradientBoostingRegressor(max_iter=150,learning_rate=0.05,l2_regularization=2,random_state=SEED)
}
regression={}
gkf=GroupKFold(n_splits=5)
for name,model in regressors.items():
    pred=np.zeros(len(yt),dtype=float)
    for tr,te in gkf.split(Xt,yt,groups):
        pipe=make_pipeline(SimpleImputer(strategy="median"),model)
        pipe.fit(Xt.iloc[tr],yt.iloc[tr]); pred[te]=pipe.predict(Xt.iloc[te])
    regression[name]={"grouped_patient_mae":float(mean_absolute_error(yt,pred)),
                      "grouped_patient_r2":float(r2_score(yt,pred))}
# Patient-grouped mean baseline
pred=np.zeros(len(yt),dtype=float)
for tr,te in gkf.split(Xt,yt,groups):
    pred[te]=float(yt.iloc[tr].mean())
regression["training_mean_baseline"]={"grouped_patient_mae":float(mean_absolute_error(yt,pred)),
                                      "grouped_patient_r2":float(r2_score(yt,pred))}
out={"classification_dataset":"UCI #470 Parkinson speech, averaged to one row per person",
     "participants":int(len(person)),"healthy":int((y==0).sum()),"parkinson":int((y==1).sum()),
     "classification_models":classification,"selected_by_cv_auc":best,
     "severity_dataset":"UCI Parkinson telemonitoring","severity_patients":int(groups.nunique()),
     "severity_rows":int(len(tel)),"severity_models":regression,
     "caveats":["cross-validation is internal, not external validation","single-source datasets",
                "severity estimates are exploratory and do not establish clinical performance",
                "research only; not a diagnostic tool"]}
(HERE/"expanded_grouped_training_metrics.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
