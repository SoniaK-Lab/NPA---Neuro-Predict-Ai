"""Aggregate the UCI Parkinsons Telemonitoring data into dashboard fixtures (telemon.js).

Usage: python3 build_telemon.py [path/to/parkinsons_updrs.csv]
Default input: ../data/real_public/parkinsons_telemonitoring/parkinsons_updrs.csv
Source: Tsanas, Little, McSharry, Ramig (2009); UCI ML Repository, CC BY 4.0.
Only per-patient summaries and 30-day bin means are embedded (no row-level recordings).
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent / "data/real_public/parkinsons_telemonitoring/parkinsons_updrs.csv"
raw = src.read_bytes()
rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
assert len(rows) == 5875, len(rows)

def mean(v): return sum(v) / len(v)

def slope(xs, ys):  # least-squares slope
    mx, my = mean(xs), mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0

by = {}
for r in rows:
    by.setdefault(int(r["subject#"]), []).append(r)
assert len(by) == 42
patients = []
for i, sid in enumerate(sorted(by), 1):
    g = by[sid]
    t = [float(r["test_time"]) for r in g]
    tot = [float(r["total_UPDRS"]) for r in g]
    patients.append({
        "id": f"TEL_{i:02d}", "age": int(g[0]["age"]), "sex": int(g[0]["sex"]),  # UCI coding: 0 = male, 1 = female
        "n": len(g), "days": round(max(t) - min(t)),
        "motor": round(mean([float(r["motor_UPDRS"]) for r in g]), 2), "total": round(mean(tot), 2),
        "slope_month": round(slope(t, tot) * 30, 2),
        "jitter": round(mean([float(r["Jitter(%)"]) for r in g]), 5),
        "shimmer": round(mean([float(r["Shimmer"]) for r in g]), 5),
        "hnr": round(mean([float(r["HNR"]) for r in g]), 3),
    })
bins = {}
for r in rows:
    b = max(0, int(float(r["test_time"]) // 30))
    bins.setdefault(b, []).append(r)
trend = [{"month": b, "n": len(g), "motor": round(mean([float(r["motor_UPDRS"]) for r in g]), 2),
          "total": round(mean([float(r["total_UPDRS"]) for r in g]), 2)} for b, g in sorted(bins.items())]
out = {"recordings": len(rows), "sha256": hashlib.sha256(raw).hexdigest(), "patients": patients, "trend": trend}
(here / "telemon.js").write_text(
    "// UCI Parkinsons Telemonitoring (Tsanas et al. 2009), CC BY 4.0. Aggregated by build_telemon.py.\n"
    "window.NP_TELEMON = " + json.dumps(out, separators=(",", ":"), allow_nan=False) + ";\n")
print(len(patients), "patients;", len(trend), "bins; sha256", out["sha256"][:12])
