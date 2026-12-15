# Checkpoint preprocessing

Training and inference share the fixed 50-column schema in
`app/services/feature_preprocessing.py`. The training scaler is fitted on
training rows only. A JSON sidecar named `<checkpoint stem>.preprocessing.json`
contains the feature order, scaler parameters and checkpoint SHA-256.

Deploy the checkpoint and its sidecar together. Checkpoints without a matching
sidecar are unavailable for inference. Re-train legacy checkpoints with the
updated pipeline and validate them before activation. Do not construct a scaler
from holdout data or use a sidecar from a different checkpoint.

The current network has no attention layer. The API returns no attention
weights. Existing stored historical weights may have been heuristic estimates.
