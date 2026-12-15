"""Transform the official UCI Parkinsons archive into dashboard fixtures.

Usage: python3 build_voice.py /path/to/parkinsons.zip
Source: https://archive.ics.uci.edu/static/public/174/parkinsons.zip
"""
import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

SHA256 = "9baccfbcdac15d6d9347b37c2a352fb31d65c52e367df5a47d7543a55c75b0ab"
archive = Path(sys.argv[1]).read_bytes()
if hashlib.sha256(archive).hexdigest() != SHA256:
    raise SystemExit("Archive checksum differs from the verified UCI release")
with zipfile.ZipFile(io.BytesIO(archive)) as z:
    rows = list(csv.DictReader(io.TextIOWrapper(z.open("parkinsons.data"), encoding="utf-8-sig")))
subjects = {}
result = []
for r in rows:
    # Preserve within-subject grouping without publishing original recording names.
    key = r["name"].rsplit("_", 1)[0]
    subject = subjects.setdefault(key, f"UCI_{len(subjects)+1:03d}")
    result.append({
        "subject": subject, "recording": f"REC_{len(result)+1:03d}",
        "status": int(r["status"]), "fo": float(r["MDVP:Fo(Hz)"]),
        "jitter": float(r["MDVP:Jitter(%)"]), "shimmer": float(r["MDVP:Shimmer"]),
        "hnr": float(r["HNR"]), "rpde": float(r["RPDE"]), "ppe": float(r["PPE"])
    })
assert len(result) == 195
out = Path(__file__).resolve().parent / "voice.js"
out.write_text("// UCI Parkinsons, CC BY 4.0. Transformed by build_voice.py; see README.\nwindow.NP_VOICE = " +
               json.dumps(result, separators=(",", ":"), allow_nan=False) + ";\n")
print(f"{len(result)} recordings; {len(subjects)} distinct source subject codes")
