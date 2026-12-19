#!/usr/bin/env python3
"""Evidence-based TRL-5 gate.

The gate deliberately fails closed: missing, synthetic, incomplete, or unverified
evidence can never be interpreted as a TRL-5 pass. It does not create evidence.
"""
import json
import math
import sys
from pathlib import Path
from typing import Any, List, Tuple

EVIDENCE_PATH = Path("models/validation/trl5_evidence.json")
REGISTRY_PATH = Path("models/registry.json")
DISEASE_THRESHOLDS = {"alzheimer": 0.85, "parkinson": 0.80}


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def _number_at_least(value: Any, minimum: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= minimum


def _number_at_most(value: Any, maximum: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value <= maximum


def _existing_file(root: Path, value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    candidate = (root / value).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        return False
    return candidate.is_file()


def evaluate(root: Path) -> List[Tuple[str, bool, str]]:
    """Return named checks, pass state, and actionable evidence detail."""
    root = Path(root)
    registry = _load_json(root / REGISTRY_PATH)
    evidence = _load_json(root / EVIDENCE_PATH)
    checks: List[Tuple[str, bool, str]] = []

    models = registry.get("models", []) if isinstance(registry, dict) else []
    current = registry.get("current_model") if isinstance(registry, dict) else None
    active = next((m for m in models if isinstance(m, dict)
                   and m.get("version") == current and m.get("is_active") is True), None)
    metrics = active.get("metrics", {}) if isinstance(active, dict) else {}
    source = ((active.get("training_data_source") if isinstance(active, dict) else None)
              or metrics.get("training_data_source") or metrics.get("data_source"))
    model_path = active.get("model_path") if isinstance(active, dict) else None
    c1 = bool(active and isinstance(source, str) and source.strip().lower() not in {"synthetic", "mock"}
              and _existing_file(root, model_path))
    checks.append(("C1 active model trained on real data", c1,
                   "Requires active registry entry, existing weights, and explicit non-synthetic training_data_source."))

    ext = evidence.get("external_validation", []) if isinstance(evidence, dict) else []
    by_disease = {disease: next((item for item in ext if isinstance(item, dict)
                                 and item.get("disease") == disease), None)
                  for disease in DISEASE_THRESHOLDS}
    training_cohorts = (active or {}).get("training_cohorts", [])
    independent = all(
        item and item.get("independent_of_training") is True
        and isinstance(item.get("cohort_id"), str) and item["cohort_id"].strip()
        and isinstance(item.get("data_source"), str)
        and item["data_source"].strip().lower() not in {"synthetic", "mock"}
        and item.get("cohort_id") not in training_cohorts
        for item in by_disease.values()
    )
    checks.append(("C2 independent external cohorts for AD and PD", independent,
                   "Requires separate real external cohort records for both diseases; cohort IDs must not overlap training_cohorts."))

    performance = all(item and _number_at_least(item.get("n"), 200)
                      and _number_at_least(item.get("auc"), DISEASE_THRESHOLDS[disease])
                      and _number_at_least(item.get("auc_ci_low"), 0.75)
                      for disease, item in by_disease.items())
    checks.append(("C2 external sample size, AUC and lower 95% CI", performance,
                   "AD AUC >=0.85; PD AUC >=0.80; each n >=200 and lower 95% CI >=0.75."))

    blinded = all(item and item.get("blinded") is True
                  and isinstance(item.get("protocol_id"), str) and item["protocol_id"].strip()
                  and _number_at_least(item.get("sensitivity"), 0.80)
                  and _number_at_least(item.get("specificity"), 0.80)
                  for item in by_disease.values())
    checks.append(("C3 blinded evaluation and operating-point performance", blinded,
                   "Both disease reports need a protocol ID, blinded evaluation, sensitivity >=0.80 and specificity >=0.80."))

    baseline = evidence.get("baseline_comparison", {}) if isinstance(evidence, dict) else {}
    baseline_ok = all(isinstance(baseline.get(disease), dict)
                      and baseline[disease].get("deep_model_justified") is True
                      for disease in DISEASE_THRESHOLDS)
    checks.append(("C4 deep model justified against baselines", baseline_ok,
                   "Requires documented, same-split baseline comparison for AD and PD."))

    calibration = all(item and _number_at_most(item.get("ece"), 0.10) for item in by_disease.values())
    checks.append(("C5 calibration ECE <=0.10", calibration,
                   "ECE must be measured and <=0.10 for both diseases."))

    fairness = all(item and _number_at_most(item.get("subgroup_auc_gap"), 0.05)
                   for item in by_disease.values())
    checks.append(("C6 subgroup AUC gap <=0.05", fairness,
                   "Age/sex subgroup analysis must be reported for both diseases."))

    drift = evidence.get("drift", {}) if isinstance(evidence, dict) else {}
    drift_ok = (isinstance(drift, dict) and _existing_file(root, drift.get("reference_file"))
                and _number_at_least(drift.get("psi_alert_threshold"), 0.01))
    checks.append(("C7 drift reference and PSI threshold", drift_ok,
                   "Requires an existing reference-distribution artifact and a positive PSI alert threshold."))

    integration = evidence.get("integration", {}) if isinstance(evidence, dict) else {}
    integration_ok = (
        isinstance(integration, dict) and integration.get("e2e_passed") is True
        and integration.get("load_test_passed") is True
        and isinstance(integration.get("environment"), str)
        and integration["environment"].strip().lower() not in {"mock", "synthetic", "development-only"}
        and isinstance(integration.get("ci_run_url"), str)
        and integration["ci_run_url"].startswith("https://")
    )
    checks.append(("C8 representative-environment integration", integration_ok,
                   "Requires passing E2E and load tests in a representative environment with a CI run URL."))

    explainability = evidence.get("explainability", {}) if isinstance(evidence, dict) else {}
    explainability_ok = (
        isinstance(explainability, dict)
        and explainability.get("method") in {"SHAP", "Integrated Gradients"}
        and explainability.get("api_output_verified") is True
        and _existing_file(root, explainability.get("validation_report"))
    )
    checks.append(("C9 validated explainability in API output", explainability_ok,
                   "Requires SHAP or Integrated Gradients, verified API output, and an existing validation report."))

    ethics = evidence.get("ethics", {}) if isinstance(evidence, dict) else {}
    ethics_ok = (
        isinstance(ethics, dict) and ethics.get("status") == "approved"
        and isinstance(ethics.get("irb_or_dua_reference"), str)
        and bool(ethics["irb_or_dua_reference"].strip())
        and isinstance(evidence, dict)
        and evidence.get("intended_use") == "clinical decision support"
    )
    checks.append(("C10 ethics/data-use approval and intended use", ethics_ok,
                   "Requires recorded approved IRB/DUA reference and intended use 'clinical decision support'."))
    return checks


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    checks = evaluate(root)
    for name, passed, detail in checks:
        print(f"{'PASS' if passed else 'FAIL'}  {name}")
        if not passed:
            print(f"      {detail}")
    complete = all(passed for _, passed, _ in checks)
    print("\nTRL 5 evidence:", "COMPLETE" if complete else "NOT YET — evidence is incomplete or unverified")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
