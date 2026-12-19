# Model card — Parkinson's speech research classifier

**Status:** Research-only. Not approved for diagnosis, screening, triage, treatment, or clinical decision support.

## Intended task
Explore classification of healthy controls versus Parkinson's disease using sustained-vowel acoustic features from UCI dataset #470.

## Data
- 252 participants: 64 healthy controls and 188 Parkinson's participants.
- 756 recordings, three per participant.
- Features are aggregated by participant using the mean across recordings.
- Source is a single research cohort; the current results do not establish cross-site generalization.

## Evaluation
Five-fold stratified cross-validation on unique participants. No participant contributes to both training and validation folds.

| Candidate | AUC | Balanced accuracy | Accuracy |
|---|---:|---:|---:|
| Logistic regression | 0.8516 | 0.7591 | 0.8175 |
| RBF SVM | 0.7955 | 0.6767 | 0.8175 |
| Random forest | 0.8469 | 0.7131 | 0.8333 |
| Extra trees | 0.8482 | 0.7312 | 0.8373 |
| Hist gradient boosting | 0.8537 | 0.6765 | 0.8095 |

The saved grouped-CV artifact uses histogram gradient boosting because it had the highest mean out-of-fold AUC. This does not mean it has a validated clinical threshold. At threshold 0.5 its balanced accuracy is lower than the other leading candidates; threshold selection requires a pre-specified clinical objective and independent validation.

## Known limitations
- Single-source cohort and sustained vowel task; external validity unknown.
- Class and sex distributions are confounded in the source data. Gender was excluded as a feature, but confounding may remain in the dataset.
- Internal cross-validation is not a substitute for an untouched external cohort.
- No external test, calibration study, prospective evaluation, or clinical utility analysis is complete.
- Not validated across microphones, languages, accents, recording environments, or comorbidities.

## Safe use
Use only for reproducible research and method development. Do not use the output to diagnose or reassure an individual, make care decisions, or communicate a disease probability to a patient. The output is not a calibrated clinical probability.
