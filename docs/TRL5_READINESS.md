# TRL 5 readiness dossier — evidence-controlled release gate

**Project:** NeuroPredict-AI (Alzheimer's disease and Parkinson's disease risk stratification)  
**Intended use:** Clinical decision support; not an autonomous diagnostic device.  
**Status:** **TRL 5 not yet demonstrated.** This document defines the evidence needed to make that claim.

## 1. Current evidence and limitations

The repository contains a substantial software implementation: FastAPI services, model-training and validation modules, registry/drift components, integration interfaces, automated tests, and deployment assets. These are engineering prerequisites, not proof of validation in a relevant clinical environment.

The repository state must not be described as TRL 5 until all of the following are supported by traceable evidence:

- A real-data trained model is active and its checkpoint exists.
- Independent, out-of-training-cohort validation has been completed for both disease tasks.
- A blinded evaluation at a prespecified operating point has reported sensitivity and specificity with confidence intervals.
- Calibration, subgroup performance, baseline comparison, explainability, integration, and ethics/data-use evidence are recorded.
- The evidence gate in `backend/scripts/trl5_gate.py` passes.

The checked-in `models/registry.json` currently contains no active model. Do not interpret sample CSVs, synthetic data, placeholder MRI arrays, code comments, proposed study plans, or target metrics as clinical evidence.

## 2. Machine-readable evidence

1. Copy `models/validation/trl5_evidence.template.json` to `models/validation/trl5_evidence.json`.
2. Populate fields only from signed/traceable study outputs. Never use targets or illustrative numbers.
3. Ensure the active registry entry records an explicit `training_data_source` and `training_cohorts`.
4. Store the validation report and drift-reference artifact at the paths recorded in the evidence file.
5. Run:

```bash
python backend/scripts/trl5_gate.py
```

The command exits with status 0 only when every required criterion passes. Missing, malformed, synthetic, or unverifiable evidence fails closed.

## 3. Exit criteria

| Criterion | Required evidence |
|---|---|
| C1 — Real-data model | Active registry version, existing checkpoint, explicit non-synthetic training source |
| C2 — External validation | Separate real external cohort for AD and PD; no overlap with training cohorts; n >= 200 each; AD AUC >= 0.85, PD AUC >= 0.80; lower 95% CI >= 0.75 |
| C3 — Blinded evaluation | Prespecified protocol ID, blinded evaluation, sensitivity >= 0.80 and specificity >= 0.80 for both tasks; full 95% CIs in the study report |
| C4 — Baselines | Deep-model justification recorded separately for AD and PD on the same held-out split |
| C5 — Calibration | ECE <= 0.10 for both tasks |
| C6 — Fairness | Maximum subgroup AUC gap <= 0.05 for age/sex analyses; disclose small or missing groups |
| C7 — Drift | Existing reference-distribution artifact and positive PSI alert threshold |
| C8 — Relevant environment | E2E and load tests pass in a representative environment; retain CI run URL |
| C9 — Explainability | SHAP or Integrated Gradients, API output verified, validation report retained |
| C10 — Ethics and data use | Approved IRB/DUA reference recorded; intended use remains clinical decision support |

These are project-defined acceptance thresholds, not universal regulatory thresholds. The study protocol, population, reference standard, operating point, missing-data policy, and statistical analysis plan must be approved before evaluating the external test set.

## 4. Study design safeguards

- Split by patient, not by image, visit, or row. Keep all records from one person in a single partition.
- Freeze preprocessing, model weights, thresholds, and analysis code before external evaluation.
- Keep external test cohorts untouched during model selection and calibration.
- Report cohort flow, exclusions, missingness, class prevalence, demographics, site/scanner differences, and confidence intervals.
- Report AD and PD separately. Do not pool endpoints to hide poor performance on either task.
- Use an independent statistician/clinical reviewer where feasible and retain protocol/version identifiers.
- Do not upload identifiable patient data, raw DICOM, credentials, or data-use-restricted cohort files to this repository.

## 5. Clinical safety and interpretation

The current inference service contains a heuristic confidence calculation and a feature-importance placeholder; these must not be presented as calibrated clinical confidence or validated explainability. Attention weights must not be fabricated when the deployed architecture does not calculate them. A model output is not a diagnosis and must not drive treatment without clinician review.

Before any clinical pilot, document intended users, patient population, contraindications, failure modes, human oversight, escalation pathways, cybersecurity controls, and post-deployment monitoring. Regulatory classification and obligations require jurisdiction-specific review; this dossier does not claim FDA clearance, CE marking, ISO certification, or regulatory compliance.

## 6. Reproducibility and release records

For each candidate model, retain:

- Model version and cryptographic checkpoint hash.
- Training cohort/source, data-use authorization, inclusion/exclusion criteria, and patient-level split manifest.
- Code commit, dependency lock, random seeds, preprocessing version, and training configuration.
- Internal and external evaluation reports, confidence intervals, subgroup analysis, calibration, and baseline comparison.
- Prespecified protocol, ethics approval/DUA reference, deviations, and reviewer sign-off.
- CI run URL, environment description, E2E/load test outputs, drift reference, and monitoring thresholds.

## 7. Decision rule

A passing script is a necessary evidence-integrity check, not an independent regulatory or clinical certification. A human clinical, statistical, quality, and regulatory review must approve the complete dossier before the project is described as TRL 5. Until then, the accurate status is **engineering prototype / TRL 4 evidence with TRL 5 validation pending**.
