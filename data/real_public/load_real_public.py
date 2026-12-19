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


def load_pd_speech() -> pd.DataFrame:
    """UCI #470 (Sakar et al.): 756 sustained-vowel recordings of 252 people, 3 each.
    64 healthy controls (class 0) and 188 Parkinson patients (class 1); 753 acoustic features.
    NOTE: sex is confounded with class (healthy group mostly women, PD group mostly men)."""
    df = pd.read_csv(BASE / "pd_speech" / "pd_speech_features.csv", header=1)  # 2-row header
    df = df.rename(columns={"id": "person_id", "class": "label"})
    extra = pd.DataFrame({
        "patient_id": "PDS_" + df["person_id"].astype(str).str.zfill(3),
        "diagnosis": df["label"].map({0: "Normal", 1: "Parkinson"}),
        "data_source": "real:pd_speech_uci470",
    })
    return pd.concat([df.drop(columns=["person_id"]), extra], axis=1)


def load_parkinsons_oxford() -> pd.DataFrame:
    """UCI #174 (Little et al.): 195 recordings, 32 subject codes (8 healthy, 24 PD)."""
    df = pd.read_csv(BASE / "parkinsons_oxford" / "parkinsons.data")
    df["patient_id"] = df["name"].str.rsplit("_", n=1).str[0]
    df = df.rename(columns={"status": "label"}).drop(columns=["name"])
    df["diagnosis"] = df["label"].map({0: "Normal", 1: "Parkinson"})
    df["data_source"] = "real:parkinsons_oxford_uci174"
    return df


if __name__ == "__main__":
    for name, fn in [("oasis2", load_oasis2), ("parkinsons_telemonitoring", load_parkinsons_telemonitoring), ("pd_speech", load_pd_speech), ("parkinsons_oxford", load_parkinsons_oxford)]:
        try:
            d = fn()
        except FileNotFoundError:
            print(name, "file not present"); continue
        print(name, d.shape, "subjects:", d["patient_id"].nunique())
