# Neuro-Predict AI — Pilot Readiness Plan

**Status reviewed:** 2026-12-19  
**Current disposition:** NOT READY for a clinical pilot or patient-care decisions. Research-only development may continue.

## 1. Intended first pilot

The first pilot must be a prospective, observational, non-interventional evaluation in which:
- Predictions are generated in shadow mode and are not shown to clinicians making care decisions.
- Standard-of-care assessment remains unchanged.
- A qualified clinical team defines the reference standard before enrollment.
- The protocol, consent/waiver, data handling, and monitoring are approved by the responsible ethics committee and institution.
- The system is not used to diagnose, rule out disease, recommend treatment, or triage patients.

Alzheimer's and Parkinson's are separate intended-use claims and require separate datasets, models, validation plans, and reports. Do not combine the current datasets into one multimodal model: their features and populations are not compatible.

## 2. Current evidence snapshot

### Parkinson's speech classification
UCI #470: 252 people (64 healthy, 188 Parkinson's), 756 sustained-vowel recordings. Recordings were averaged to one row per person, and five-fold stratified cross-validation was run on people.

| Model | Grouped CV AUC | Balanced accuracy | Accuracy |
|---|---:|---:|---:|
| Logistic regression | 0.852 | 0.759 | 0.817 |
| RBF SVM | 0.795 | 0.677 | 0.817 |
| Random forest | 0.847 | 0.713 | 0.833 |
| Extra trees | 0.848 | 0.731 | 0.837 |
| Hist gradient boosting | 0.854 | 0.677 | 0.810 |

These are internal cross-validation estimates from one source, not external validation. The highest AUC model is not automatically the best operating point. Sensitivity, specificity, calibration, confidence intervals, subgroup performance, and a locked independent test cohort are still required.

### Parkinson's severity regression
UCI telemonitoring: 42 people and 5,875 repeated recordings. Patient-grouped cross-validation produced MAE 9.37 for extra trees, versus 8.79 for a training-mean baseline. R² was negative for all evaluated models. This task is NOT ready for pilot use; current models do not outperform the baseline.

### Alzheimer's classification
The OASIS-2 data file is not present in this checkout. Existing repository baseline results are historical and must be reproduced from the authorized data before use. The user's Colab data has not yet been transferred or inspected. No Alzheimer's model is approved or validated by this work.

## 3. Mandatory gates before a shadow-mode pilot

### Data and cohort
- Written data-use permissions and institutional approvals for each dataset.
- Data provenance, version, license, cohort flow, inclusion/exclusion criteria, and label definition documented.
- Patient-level de-duplication and split isolation; no patient in more than one partition.
- No label leakage, post-outcome features, or identifiers in model inputs.
- Independent external cohort from a different site or source; no tuning on the external test set.
- Pre-specified sample size and power justification from the clinical/statistical lead.

### Model evaluation
- Locked model, preprocessing, feature schema, and decision threshold before external testing.
- Report ROC-AUC and PR-AUC with confidence intervals, sensitivity, specificity, PPV, NPV, and confusion matrix at a pre-specified threshold.
- Calibration plot, Brier score, and expected calibration error.
- Subgroup results by clinically relevant age/sex/site groups where sample sizes permit; report uncertainty, not just point estimates.
- Compare with simple clinical and majority/mean baselines.
- Missingness, out-of-range, device/site shift, and out-of-distribution behavior tested.
- Independent statistical review of analysis plan and results.

### Software and operations
- Model artifact checksum, version, training-data manifest, feature order, preprocessing, and reproducible environment captured.
- API contract and model output semantics documented; no field named "confidence" unless empirically calibrated.
- Authentication, role-based access, audit logging, encryption, retention/deletion, backups, and incident response verified.
- End-to-end, integration, security, load, and recovery tests pass in a staging environment.
- Monitoring for input drift, missingness, performance degradation, and failures.
- Human factors/usability evaluation and clinician training completed.
- Rollback plan and named clinical/technical owners.

### Clinical and regulatory
- Intended use, target population, care setting, user, output, and foreseeable misuse documented.
- Ethics committee approval and data-use agreements recorded.
- Regulatory classification and obligations assessed by qualified local regulatory counsel/authority.
- Prospective protocol and statistical analysis plan approved before enrollment.
- No clinical decisions based on model output during initial shadow phase.

## 4. Stop / pause criteria

Pause data collection or model output if any of the following occurs:
- Data provenance, consent, permission, or privacy incident is unresolved.
- Model receives unsupported or out-of-range inputs without safe rejection.
- Unexpected subgroup performance gap or systematic failure is observed.
- Model artifact, preprocessing, or threshold changes after lock.
- Calibration or performance falls outside pre-registered limits.
- Clinicians or participants mistake research output for a diagnosis.
- Safety, security, or audit logging controls fail.

## 5. Immediate engineering actions

1. Keep current Parkinson speech model in research-only storage; do not register it as active in the production model registry.
2. Resolve the poor Parkinson severity regression performance before any progression/severity claim.
3. Transfer the authorized Alzheimer's dataset from Colab, validate schema and subject IDs, and reproduce subject-grouped evaluation.
4. Obtain an independent cohort for each disease task.
5. Build a model-specific inference adapter only after feature compatibility and external validation are established.
6. Run the repository TRL gate after evidence artifacts are produced. A failed gate means the corresponding readiness claim cannot be made.

## 6. Current TRL assessment

The repository dossier describes engineering foundations at approximately TRL 4. The current public-data experiments add research evidence but do not establish validation in a relevant clinical environment. TRL 5 remains unachieved: the machine-checkable gate currently fails because there is no active real-data production model and no qualifying independent external validation artifact. This is a deliberate safety boundary, not a training failure.
