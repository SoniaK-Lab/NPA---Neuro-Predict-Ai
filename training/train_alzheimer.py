#!/usr/bin/env python3
"""Train a small baseline CNN on the Kaggle augmented Alzheimer MRI dataset.

This is a research/prototyping pipeline, not a clinically validated diagnostic model.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
PREFERRED_DIRS = ("OriginalDataset", "AugmentedAlzheimerDataset")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def download_kaggle_dataset(dataset_slug: str, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / ".kaggle_download_complete"
    if marker.exists():
        return
    if not os.environ.get("KAGGLE_USERNAME") or not os.environ.get("KAGGLE_KEY"):
        raise RuntimeError(
            "Kaggle credentials are missing. Add repository Actions secrets "
            "KAGGLE_USERNAME and KAGGLE_KEY."
        )
    cmd = [
        "kaggle", "datasets", "download",
        "-d", dataset_slug, "-p", str(destination), "--unzip",
    ]
    subprocess.run(cmd, check=True)
    marker.write_text(dataset_slug, encoding="utf-8")


def image_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def find_class_root(dataset_dir: Path) -> tuple[Path, bool]:
    candidates: list[tuple[Path, list[Path]]] = []
    for root, dirs, _ in os.walk(dataset_dir):
        root_path = Path(root)
        class_dirs = []
        for name in dirs:
            child = root_path / name
            if image_files(child):
                class_dirs.append(child)
        if len(class_dirs) >= 2:
            candidates.append((root_path, class_dirs))

    if not candidates:
        raise RuntimeError(
            f"No image-folder class structure found under {dataset_dir}. "
            "Expected one folder per class, containing MRI image files."
        )

    for preferred in PREFERRED_DIRS:
        for root, class_dirs in candidates:
            if root.name.lower() == preferred.lower():
                return root, preferred == "AugmentedAlzheimerDataset"

    # Select the candidate with the most immediate class folders and images.
    root, class_dirs = max(
        candidates,
        key=lambda item: (len(item[1]), sum(len(image_files(p)) for p in item[1])),
    )
    return root, "augment" in root.name.lower()


class AlzheimerMRIDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], image_size: int, augment: bool = False):
        self.samples = samples
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            if self.augment and random.random() < 0.5:
                image = ImageOps.mirror(image)
            array = np.asarray(image, dtype=np.float32) / 255.0
        # ImageNet-like channel normalization without downloading pretrained weights.
        array = (array - 0.5) / 0.5
        tensor = torch.from_numpy(array.transpose(2, 0, 1).copy())
        return tensor, label


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(96, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.35), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=Path("datasets/alzheimer/kaggle"))
    parser.add_argument("--output-dir", type=Path, default=Path("training-output"))
    parser.add_argument("--dataset-slug", default=os.getenv("KAGGLE_DATASET", "uraninjo/augmented-alzheimer-mri-dataset"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch-size must be positive integers")

    seed_everything(args.seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not any(args.dataset_dir.rglob("*")):
        print(f"Downloading Kaggle dataset: {args.dataset_slug}")
        download_kaggle_dataset(args.dataset_slug, args.dataset_dir)

    class_root, augmented_source = find_class_root(args.dataset_dir)
    class_dirs = sorted(p for p in class_root.iterdir() if p.is_dir() and image_files(p))
    class_names = [p.name for p in class_dirs]
    samples: list[tuple[Path, int]] = []
    for label, folder in enumerate(class_dirs):
        samples.extend((path, label) for path in image_files(folder))

    if len(class_names) < 2:
        raise RuntimeError("At least two image classes are required.")
    counts = Counter(label for _, label in samples)
    if min(counts.values()) < 2:
        raise RuntimeError("Every class must contain at least two images for stratified splitting.")

    labels = [label for _, label in samples]
    train_samples, val_samples = train_test_split(
        samples, test_size=0.2, random_state=args.seed, stratify=labels
    )
    print(f"Dataset root: {class_root}")
    print(f"Classes: {dict(zip(class_names, [counts[i] for i in range(len(class_names))]))}")
    if augmented_source:
        print(
            "WARNING: Augmented images detected. Random image-level splitting can leak "
            "near-duplicate/augmented versions across train and validation. Treat metrics "
            "as exploratory only; obtain subject IDs and perform subject-level splitting."
        )
    else:
        print(
            "WARNING: Subject identifiers were not inferred. Confirm participant-level "
            "independence before interpreting validation metrics."
        )

    train_loader = DataLoader(
        AlzheimerMRIDataset(train_samples, args.image_size, augment=True),
        batch_size=args.batch_size, shuffle=True, num_workers=0,
    )
    val_loader = DataLoader(
        AlzheimerMRIDataset(val_samples, args.image_size, augment=False),
        batch_size=args.batch_size, shuffle=False, num_workers=0,
    )

    device = torch.device("cpu")  # GitHub-hosted standard runners do not provide a GPU.
    model = SmallCNN(len(class_names)).to(device)
    train_counts = Counter(label for _, label in train_samples)
    weights = torch.tensor(
        [len(train_samples) / (len(class_names) * train_counts[i]) for i in range(len(class_names))],
        dtype=torch.float32,
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_f1 = -1.0
    best_true_labels: list[int] = []
    best_predictions: list[int] = []
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        model.eval()
        true_labels, predictions = [], []
        with torch.no_grad():
            for images, targets in val_loader:
                logits = model(images.to(device))
                predictions.extend(logits.argmax(dim=1).cpu().tolist())
                true_labels.extend(targets.tolist())

        val_acc = accuracy_score(true_labels, predictions)
        val_f1 = f1_score(true_labels, predictions, average="macro", zero_division=0)
        epoch_loss = running_loss / max(1, len(train_samples))
        history.append({"epoch": epoch, "train_loss": epoch_loss, "val_accuracy": val_acc, "val_macro_f1": val_f1})
        print(f"Epoch {epoch}/{args.epochs} loss={epoch_loss:.4f} val_acc={val_acc:.4f} val_macro_f1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_true_labels = list(true_labels)
            best_predictions = list(predictions)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "image_size": args.image_size,
                    "architecture": "SmallCNN",
                    "seed": args.seed,
                },
                args.output_dir / "alzheimer_cnn.pt",
            )

    metrics = {
        "dataset_slug": args.dataset_slug,
        "dataset_root": str(class_root),
        "class_names": class_names,
        "total_images": len(samples),
        "train_images": len(train_samples),
        "validation_images": len(val_samples),
        "validation_accuracy": float(accuracy_score(best_true_labels, best_predictions)),
        "validation_macro_f1": float(f1_score(best_true_labels, best_predictions, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(best_true_labels, best_predictions, labels=list(range(len(class_names)))).tolist(),
        "classification_report": classification_report(
            best_true_labels, best_predictions, labels=list(range(len(class_names))),
            target_names=class_names, output_dict=True, zero_division=0,
        ),
        "history": history,
        "device": str(device),
        "clinical_validation": False,
        "caution": (
            "Exploratory image-level validation only. Not a clinical diagnostic result. "
            "Subject-level splitting, independent external validation, and leakage audits are required."
        ),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ("total_images", "validation_accuracy", "validation_macro_f1", "device")}, indent=2))


if __name__ == "__main__":
    main()
