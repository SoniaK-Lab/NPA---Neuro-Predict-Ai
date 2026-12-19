"""Loaders for the REAL public datasets stored in data/real_public/.

Every returned frame carries `data_source` = "real:<dataset>" so real records can
never be confused with the synthetic ones produced by generate_100k_patients.py
(those use "synthetic"/SYN_ ids).

These datasets do NOT contain amyloid_beta, tau_protein, dopamine_level or the
detailed MRI regional volumes that the synthetic generator emits. Columns that a
dataset does not provide are left out (not filled in).
"""
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent


def load_oasis2() -> pd.DataFrame:
    """OASIS-2 longitudinal: 150 subjects, 373 MRI visits (ages 60-96)."""
    df = pd.read_csv(BASE / "oasis2" / "oasis_longitudinal.csv")
    out = pd.DataFrame(
        {
            "patient_id": df["Subject ID"],
            "visit": df["Visit"],
            "age": df["Age"],
            "gender": df["M/F"].map({"M": "male", "F": "female"}),
            "education_years": df["EDUC"],
            "ses": df["SES"],
            "mmse_score": df["MMSE"],
            "cdr": df["CDR"],
            "etiv": df["eTIV"],
            "nwbv": df["nWBV"],
            "asf": df["ASF"],
            "original_group": df["Group"],
        }
    )
    # Converted = nondemented at first visit, demented later; treated as AD-spectrum.
    out["label"] = (df["Group"] != "Nondemented").astype(int)  # 0 control, 1 dementia/converted
    out["diagnosis"] = out["label"].map({0: "Normal", 1: "Alzheimer"})
    out["data_source"] = "real:oasis2"
    return out


def load_parkinsons_telemonitoring() -> pd.DataFrame:
    """Oxford/Intel telemonitoring: 42 early-stage PD patients, 5,875 voice recordings."""
    df = pd.read_csv(BASE / "parkinsons_telemonitoring" / "parkinsons_updrs.csv")
    df = df.rename(columns={"subject#": "patient_id"})
    df["patient_id"] = "PDT_" + df["patient_id"].astype(str).str.zfill(3)
    df["diagnosis"] = "Parkinson"
    df["label"] = 2
    df["data_source"] = "real:parkinsons_telemonitoring"
    return df


if __name__ == "__main__":
    for name, fn in [("oasis2", load_oasis2), ("parkinsons_telemonitoring", load_parkinsons_telemonitoring)]:
        d = fn()
        print(name, d.shape, "subjects:", d["patient_id"].nunique())
