"""Fetch the original OpenNeuro image and create the dashboard preview."""
import base64
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
URL = "https://s3.amazonaws.com/openneuro.org/ds000114/sub-01/ses-test/anat/sub-01_ses-test_T1w.nii.gz"
SHA256 = "2bbe4430223d9b9ce47d4dab3ff398a69fefbb481cbf3bd136e07f363a73919c"
TARGET = ROOT / "raw" / "sub-01_ses-test_T1w.nii.gz"

def main():
    if TARGET.exists():
        data = TARGET.read_bytes()
    else:
        with urlopen(URL, timeout=90) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit("MRI checksum mismatch")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_bytes(data)

    import nibabel as nib
    import numpy as np
    from PIL import Image
    image = nib.as_closest_canonical(nib.load(str(TARGET)))
    volume = image.get_fdata(dtype=np.float32)
    z = 190
    lo, hi = np.percentile(volume[volume > 0], [2, 99])
    plane = np.clip((volume[:, :, z].T[::-1] - lo) / (hi - lo) * 255, 0, 255).astype("uint8")
    # Correct the in-plane voxel aspect ratio for display only.
    preview = Image.fromarray(plane).resize(
        (plane.shape[1], round(plane.shape[0] * image.header.get_zooms()[1] / image.header.get_zooms()[0])),
        Image.Resampling.BILINEAR)
    buffer = io.BytesIO()
    preview.save(buffer, format="PNG", optimize=True)
    result = {
        "dataset": "OpenNeuro ds000114", "doi": "10.18112/openneuro.ds000114.v1.0.2",
        "license": "CC0", "shape": list(image.shape),
        "voxel_mm": [round(float(x), 3) for x in image.header.get_zooms()[:3]],
        "slice_index": z, "sha256": SHA256, "source_url": URL,
        "preview": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    }
    (ROOT.parent / "mri-preview.js").write_text("window.NP_MRI = " + json.dumps(result) + ";\n")
    print("Verified original:", TARGET, "shape:", image.shape)

if __name__ == "__main__":
    main()
