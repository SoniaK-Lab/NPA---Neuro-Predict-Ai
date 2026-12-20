"""Validate downloaded OpenNeuro T1w NIfTI files and emit aggregate QC only.

This is an ingestion/QC step, not a feature extractor or diagnostic model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--participants-tsv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    participants = pd.read_csv(args.participants_tsv, sep="\t")
    required = {"participant_id", "group"}
    missing_cols = required.difference(participants.columns)
    if missing_cols:
        raise ValueError(f"participants.tsv missing columns: {sorted(missing_cols)}")
    if participants["participant_id"].duplicated().any():
        raise ValueError("Duplicate participant IDs in participants.tsv")

    expected = set(participants["participant_id"].astype(str))
    found = sorted(args.dataset_dir.glob("sub-*/anat/sub-*_T1w.nii.gz"))
    by_subject = {p.parts[-3]: p for p in found}
    if len(by_subject) != len(found):
        raise ValueError("More than one T1w file found for at least one subject")
    missing = sorted(expected.difference(by_subject))
    if missing:
        raise ValueError(
            f"Missing downloaded T1w scans for {len(missing)} participants; "
            "refusing to report a complete cohort QC."
        )

    records = []
    for row in participants.itertuples(index=False):
        participant_id = str(row.participant_id)
        image_path = by_subject[participant_id]
        if not image_path.exists() or image_path.stat().st_size < 1024:
            raise ValueError(
                f"{participant_id}: T1w file is still an annex pointer or is too small"
            )
        image = nib.load(str(image_path))
        if len(image.shape) != 3:
            raise ValueError(f"{participant_id}: expected 3D T1w, got {image.shape}")
        if any(int(axis) < 32 for axis in image.shape):
            raise ValueError(f"{participant_id}: implausibly small image shape {image.shape}")
        spacing = tuple(float(v) for v in image.header.get_zooms()[:3])
        if not all(np.isfinite(spacing)) or any(v <= 0 or v > 10 for v in spacing):
            raise ValueError(f"{participant_id}: invalid voxel spacing {spacing}")

        # Sparse sampling is used for basic file integrity/QC only, not prediction.
        proxy = image.dataobj
        sampled = np.asarray(proxy[::8, ::8, ::8], dtype=np.float32)
        finite_fraction = float(np.isfinite(sampled).mean())
        if finite_fraction < 1.0:
            raise ValueError(f"{participant_id}: non-finite sampled voxel values")
        nonzero_fraction = float(np.count_nonzero(sampled) / sampled.size)
        if nonzero_fraction < 0.01:
            raise ValueError(f"{participant_id}: image appears empty")

        records.append({
            "group": str(row.group),
            "shape": [int(v) for v in image.shape],
            "voxel_spacing_mm": list(spacing),
            "finite_fraction": finite_fraction,
            "nonzero_fraction": nonzero_fraction,
        })

    frame = pd.DataFrame(records)
    result = {
        "dataset_id": "ds005892",
        "dataset_snapshot": "1.0.0",
        "task": "T1w MRI download and integrity/QC validation",
        "n_participants": int(len(frame)),
        "group_counts": {
            str(k): int(v) for k, v in participants["group"].value_counts().sort_index().items()
        },
        "t1w_files_validated": int(len(records)),
        "shape_counts": {
            "x".join(map(str, shape)): int(count)
            for shape, count in frame["shape"].value_counts().items()
        },
        "mean_voxel_spacing_mm": [
            float(frame["voxel_spacing_mm"].apply(lambda x: x[i]).mean())
            for i in range(3)
        ],
        "mean_nonzero_fraction_sparse_sample": float(frame["nonzero_fraction"].mean()),
        "prediction_features_extracted": False,
        "model_trained": False,
        "limitations": [
            "This report validates file availability and basic image integrity only.",
            "No image-derived predictive features or model were trained.",
            "No raw MRI files or participant identifiers are included in this artifact.",
        ],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
