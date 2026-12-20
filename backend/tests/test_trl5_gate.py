"""Fail-closed tests for the TRL-5 evidence gate."""
import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "trl5_gate.py"
SPEC = importlib.util.spec_from_file_location("trl5_gate", SCRIPT)
GATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GATE)


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def complete_fixture(root: Path):
    (root / "models" / "weights.pth").write_bytes(b"test checkpoint placeholder")
    (root / "models" / "validation" / "drift-reference.json").write_text("{}", encoding="utf-8")
    (root / "models" / "validation" / "explainability-report.md").write_text("verified", encoding="utf-8")
    write_json(root / "models" / "registry.json", {
        "current_model": "v1",
        "models": [{
            "version": "v1", "is_active": True, "model_path": "models/weights.pth",
            "training_data_source": "ADNI", "training_cohorts": ["ADNI"],
        }],
    })
    write_json(root / "models" / "validation" / "trl5_evidence.json", {
        "intended_use": "clinical decision support",
        "external_validation": [
            {"disease": "alzheimer", "cohort_id": "AIBL", "data_source": "AIBL",
             "independent_of_training": True, "n": 240, "auc": 0.87, "auc_ci_low": 0.80,
             "sensitivity": 0.83, "specificity": 0.84, "ece": 0.08,
             "subgroup_auc_gap": 0.03, "blinded": True, "protocol_id": "IRB-AD-01"},
            {"disease": "parkinson", "cohort_id": "PPMI-EXT", "data_source": "PPMI",
             "independent_of_training": True, "n": 220, "auc": 0.82, "auc_ci_low": 0.76,
             "sensitivity": 0.81, "specificity": 0.82, "ece": 0.09,
             "subgroup_auc_gap": 0.04, "blinded": True, "protocol_id": "IRB-PD-01"},
        ],
        "baseline_comparison": {
            "alzheimer": {"deep_model_justified": True},
            "parkinson": {"deep_model_justified": True},
        },
        "drift": {"reference_file": "models/validation/drift-reference.json", "psi_alert_threshold": 0.2},
        "integration": {"environment": "clinical-simulation", "e2e_passed": True,
                        "load_test_passed": True, "ci_run_url": "https://github.com/example/actions/runs/1"},
        "explainability": {"method": "SHAP", "api_output_verified": True,
                           "validation_report": "models/validation/explainability-report.md"},
        "ethics": {"status": "approved", "irb_or_dua_reference": "IRB-123"},
    })


def test_complete_evidence_passes(tmp_path):
    complete_fixture(tmp_path)
    assert all(passed for _, passed, _ in GATE.evaluate(tmp_path))


def test_missing_evidence_fails_closed(tmp_path):
    checks = GATE.evaluate(tmp_path)
    assert checks
    assert not any(passed for _, passed, _ in checks)


def test_synthetic_external_cohort_is_rejected(tmp_path):
    complete_fixture(tmp_path)
    path = tmp_path / "models" / "validation" / "trl5_evidence.json"
    evidence = json.loads(path.read_text(encoding="utf-8"))
    evidence["external_validation"][0]["data_source"] = "synthetic"
    path.write_text(json.dumps(evidence), encoding="utf-8")
    checks = {name: passed for name, passed, _ in GATE.evaluate(tmp_path)}
    assert checks["C2 independent external cohorts for AD and PD"] is False


def test_training_cohort_cannot_be_reused_as_external(tmp_path):
    complete_fixture(tmp_path)
    path = tmp_path / "models" / "validation" / "trl5_evidence.json"
    evidence = json.loads(path.read_text(encoding="utf-8"))
    evidence["external_validation"][0]["cohort_id"] = "ADNI"
    path.write_text(json.dumps(evidence), encoding="utf-8")
    checks = {name: passed for name, passed, _ in GATE.evaluate(tmp_path)}
    assert checks["C2 independent external cohorts for AD and PD"] is False


def test_missing_checkpoint_fails_model_gate(tmp_path):
    complete_fixture(tmp_path)
    (tmp_path / "models" / "weights.pth").unlink()
    checks = {name: passed for name, passed, _ in GATE.evaluate(tmp_path)}
    assert checks["C1 active model trained on real data"] is False
