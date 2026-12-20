"""Train NeuroPredict-AI using the maintained trainer and held-out validation pipeline.

The input CSV must contain clinical feature columns plus binary
`alzheimer_label` and `parkinson_label` columns. Patient-level splitting is
used automatically when `patient_id` is present.
"""
import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.config import settings
from app.services.training.trainer import ModelTrainer
from app.services.training.validator import ClinicalValidator
from app.services.feature_preprocessing import copy_checkpoint

logger = logging.getLogger("neuropredict.training")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-file", required=True, help="Labeled clinical training CSV")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument(
        "--set-active",
        action="store_true",
        help="Promote the evaluated checkpoint to ENSEMBLE_MODEL_PATH",
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("epochs, batch-size, and patience must be positive")
    if not 0 < args.test_size < 1 or not 0 < args.val_size < 1:
        parser.error("test-size and val-size must each be between 0 and 1")
    if args.test_size + args.val_size >= 1:
        parser.error("test-size + val-size must be less than 1")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("learning-rate must be positive and weight-decay non-negative")
    return args


def main():
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    csv_path = Path(args.csv_file)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Training CSV not found: {csv_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = Path(args.model_dir) if args.model_dir else Path(settings.MODELS_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(csv_path)
    required_labels = {"alzheimer_label", "parkinson_label"}
    missing_labels = required_labels.difference(frame.columns)
    if missing_labels:
        raise ValueError(f"Training CSV is missing required label columns: {sorted(missing_labels)}")
    for label in sorted(required_labels):
        values = pd.to_numeric(frame[label], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all() or not np.isin(values, [0.0, 1.0]).all():
            raise ValueError(f"{label} must contain only finite binary values (0 or 1)")
        if len(np.unique(values)) < 2:
            raise ValueError(f"{label} must contain both positive and negative examples")

    trainer = ModelTrainer(input_dim=50, device=device)
    trainer.models_dir = model_dir
    train_loader, val_loader, test_loader = trainer.prepare_data(
        str(csv_path),
        test_size=args.test_size,
        val_size=args.val_size,
        random_seed=args.seed,
        batch_size=args.batch_size,
    )
    if trainer.scaler is None:
        raise RuntimeError("Training scaler was not fitted; refusing to save a checkpoint")

    trainer.train(
        train_loader,
        val_loader,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        early_stopping_patience=args.patience,
        seed=args.seed,
    )

    # Save the best in-memory weights and the exact train-fitted preprocessing
    # parameters together. Inference verifies the sidecar against this checkpoint.
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    checkpoint_name = f"neuropredict_{timestamp}.pth"
    trainer.save_model(checkpoint_name, metadata={
        "training_csv": csv_path.name,
        "training_seed": args.seed,
        "device": str(device),
        "synthetic_data": False,
        "intended_use": "research_only_pending_external_clinical_validation",
    })
    checkpoint_path = model_dir / checkpoint_name

    validator = ClinicalValidator()
    validation = validator.validate_model(
        trainer.model,
        test_loader,
        device,
        subgroup_features=trainer.test_subgroups,
    )
    report = validator.generate_validation_report(
        save_path=str(model_dir / f"validation_{timestamp}.txt")
    )
    metrics_path = model_dir / f"validation_{timestamp}.json"
    metrics_path.write_text(json.dumps({
        "checkpoint": checkpoint_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "split_method": trainer.split_method,
        "validation": validation,
        "clinical_status": "research_only_not_clinically_validated",
    }, indent=2, allow_nan=False))

    logger.info("Saved checkpoint: %s", checkpoint_path)
    logger.info("Saved validation metrics: %s", metrics_path)
    logger.info("\n%s", report)

    if args.set_active:
        destination = Path(settings.ENSEMBLE_MODEL_PATH)
        copy_checkpoint(checkpoint_path, destination)
        logger.warning(
            "Checkpoint promoted to %s. This is a technical activation only; "
            "it is not evidence of clinical validation or authorization for care.",
            destination,
        )


if __name__ == "__main__":
    main()
