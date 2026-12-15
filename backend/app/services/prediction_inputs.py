"""Build the current model's input without inventing missing clinical values."""
from datetime import date
from math import isfinite
from numbers import Real

RECORD_NUMERIC_FIELDS = (
    "mmse_score", "moca_score", "memory_score", "attention_score",
    "executive_function_score", "amyloid_beta", "tau_protein",
    "dopamine_level", "hippocampal_volume", "cortical_thickness",
    "ventricular_volume", "white_matter_hyperintensities", "brain_volume_total",
)


class InvalidPredictionInputs(ValueError):
    def __init__(self, fields: list[str]):
        self.fields = sorted(set(fields))
        super().__init__("Missing or invalid prediction inputs")


def build_prediction_inputs(patient, record, today: date | None = None) -> dict:
    today = today or date.today()
    invalid = []
    data = {}
    birth = getattr(patient, "date_of_birth", None)
    if not isinstance(birth, date) or birth > today:
        invalid.append("date_of_birth")
    else:
        data["age"] = (today - birth).days / 365.25

    gender = getattr(patient, "gender", None)
    gender = getattr(gender, "value", gender)
    if gender not in ("male", "female"):
        invalid.append("gender")
    else:
        data["gender"] = gender

    for source, fields in ((patient, ("education_years",)), (record, RECORD_NUMERIC_FIELDS)):
        for field in fields:
            value = getattr(source, field, None)
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
                invalid.append(field)
                continue
            maximum = 30 if field in ("mmse_score", "moca_score") else (
                100 if field in ("memory_score", "attention_score", "executive_function_score") else None
            )
            if maximum is not None and value > maximum:
                invalid.append(field)
                continue
            data[field] = value

    apoe = getattr(record, "apoe_e4_status", None)
    if not isinstance(apoe, bool):
        invalid.append("apoe_e4_status")
    else:
        data["apoe_e4_status"] = apoe

    if invalid:
        raise InvalidPredictionInputs(invalid)
    return data
