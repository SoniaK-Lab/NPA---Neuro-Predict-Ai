"""Generate synthetic-only demonstration data and optionally run the training CLI.

Synthetic cohorts are artificial software-test fixtures. Metrics from them are
not clinical evidence and must never be used for diagnosis or checkpoint promotion.
"""
import argparse
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("neuropredict.synthetic")


def generate_synthetic_data(n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    if n_samples < 30:
        raise ValueError("n_samples must be at least 30")
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_samples):
        diagnosis = rng.choice(["Alzheimer", "Parkinson", "Normal"], p=[0.30, 0.20, 0.50])
        alzheimer = int(diagnosis == "Alzheimer")
        parkinson = int(diagnosis == "Parkinson")
        age = np.clip(rng.normal({"Alzheimer": 75, "Parkinson": 70, "Normal": 65}[diagnosis], 8), 50, 95)
        mmse = np.clip(rng.normal({"Alzheimer": 20, "Parkinson": 26, "Normal": 28}[diagnosis], 3), 0, 30)
        moca = np.clip(rng.normal({"Alzheimer": 18, "Parkinson": 24, "Normal": 26}[diagnosis], 3), 0, 30)
        memory = np.clip(rng.normal({"Alzheimer": 35, "Parkinson": 55, "Normal": 75}[diagnosis], 10), 0, 100)
        amyloid = rng.normal({"Alzheimer": 650, "Parkinson": 550, "Normal": 500}[diagnosis], 65)
        tau = rng.normal({"Alzheimer": 350, "Parkinson": 220, "Normal": 180}[diagnosis], 45)
        dopamine = rng.normal({"Alzheimer": 90, "Parkinson": 60, "Normal": 110}[diagnosis], 12)
        hippocampus = rng.normal({"Alzheimer": 2500, "Parkinson": 3200, "Normal": 3800}[diagnosis], 300)
        cortex = rng.normal({"Alzheimer": 2.0, "Parkinson": 2.4, "Normal": 2.6}[diagnosis], 0.2)
        row = {
            "patient_id": f"SYN-{i:06d}",
            "age": float(age),
            "gender": str(rng.choice(["male", "female"])),
            "education_years": int(rng.choice([8, 12, 14, 16, 18, 20])),
            "mmse_score": float(mmse),
            "moca_score": float(moca),
            "memory_score": float(memory),
            "attention_score": float(np.clip(rng.normal(65 if not (alzheimer or parkinson) else 50, 10), 0, 100)),
            "executive_function_score": float(np.clip(rng.normal(68 if not (alzheimer or parkinson) else 48, 10), 0, 100)),
            "amyloid_beta": float(np.clip(amyloid, 200, 1000)),
            "tau_protein": float(np.clip(tau, 50, 600)),
            "dopamine_level": float(np.clip(dopamine, 30, 150)),
            "apoe_e4_status": int(rng.binomial(1, 0.3)),
            "hippocampal_volume": float(np.clip(hippocampus, 1500, 5000)),
            "cortical_thickness": float(np.clip(cortex, 1.5, 3.5)),
            "ventricular_volume": float(np.clip(rng.normal(35000 + 5000 * (alzheimer or parkinson), 7000), 20000, 70000)),
            "white_matter_hyperintensities": float(np.clip(rng.exponential(2 if (alzheimer or parkinson) else 1), 0, 10)),
            "brain_volume_total": float(np.clip(rng.normal(1200000 - 50000 * alzheimer, 90000), 900000, 1500000)),
            "alzheimer_label": alzheimer,
            "parkinson_label": parkinson,
            "diagnosis_demo_only": diagnosis,
        }
        # The current model consumes 32 engineered numeric imaging slots, not raw MRI.
        imaging_center = 0.8 if alzheimer else (0.4 if parkinson else 0.0)
        for j in range(32):
            row[f"imaging_feature_{j}"] = float(rng.normal(imaging_center, 0.5))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="data/synthetic")
    parser.add_argument("--train", action="store_true", help="Run the research training CLI on this synthetic fixture")
    args = parser.parse_args()
    if args.samples < 30:
        parser.error("--samples must be at least 30")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "synthetic_dataset.csv"
    frame = generate_synthetic_data(args.samples, args.seed)
    frame.to_csv(csv_path, index=False)
    logger.warning("Generated synthetic-only data at %s; results are not clinical evidence.", csv_path)

    if args.train:
        command = [
            sys.executable, str(Path(__file__).with_name("train_model.py")),
            "--csv-file", str(csv_path), "--seed", str(args.seed),
            "--model-dir", str(output_dir / "models"),
        ]
        logger.warning("Starting a synthetic demonstration training run; do not activate its checkpoint.")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
