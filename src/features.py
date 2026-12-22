
import ast
import pandas as pd


def parse_evidences(value):
    """
    Convert the serialized evidence list into Python tokens.
    Supports lists, tuples, and string representations.
    """
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value]

    if value is None:
        return []

    if isinstance(value, float) and pd.isna(value):
        return []

    if isinstance(value, str):
        value = value.strip()

        if not value:
            return []

        try:
            parsed = ast.literal_eval(value)

            if isinstance(parsed, (list, tuple, set)):
                return [str(item) for item in parsed]

        except (ValueError, SyntaxError):
            pass

        return [value]

    return []


def row_to_features(
    row,
    evidence_meta=None,
    enriched=True,
    antecedent_ids=None
):
    """
    Convert one patient record into a feature dictionary.

    Baseline features:
    - Age
    - Sex
    - Evidence indicators

    Enriched features:
    - Evidence count
    - Antecedent count
    - Symptom count
    - Age band
    """

    features = {}

    # -----------------------------
    # 1. AGE FEATURE
    # -----------------------------
    try:
        age = float(row.get("AGE", 0))
    except (TypeError, ValueError):
        age = 0.0

    features["AGE_YEARS"] = age

    # -----------------------------
    # 2. SEX FEATURES
    # -----------------------------
    sex = str(row.get("SEX", "UNKNOWN")).strip().upper()

    features["SEX_M"] = int(sex in ("M", "MALE"))
    features["SEX_F"] = int(sex in ("F", "FEMALE"))

    # -----------------------------
    # 3. EVIDENCE FEATURES
    # -----------------------------
    tokens = parse_evidences(row.get("EVIDENCES", []))

    for token in tokens:
        features[f"EVIDENCE_{token}"] = 1

    # -----------------------------
    # 4. ENRICHED FEATURES
    # -----------------------------
    if enriched:

        # Total evidence count
        features["DERIVED_EVIDENCE_COUNT"] = len(tokens)

        # Antecedent count
        antecedent_count = 0

        if antecedent_ids is not None:
            for token in tokens:
                evidence_id = token.split("_@_")[0]

                if evidence_id in antecedent_ids:
                    antecedent_count += 1

        features["DERIVED_ANTECEDENT_COUNT"] = antecedent_count

        # Symptom count
        symptom_count = 0

        for token in tokens:
            evidence_id = token.split("_@_")[0]

            if isinstance(evidence_meta, dict):
                metadata = evidence_meta.get(evidence_id, {})

                if (
                    isinstance(metadata, dict)
                    and metadata.get("is_antecedent") is not True
                ):
                    symptom_count += 1

        features["DERIVED_SYMPTOM_COUNT"] = symptom_count

        # Age bands
        if age <= 1:
            age_band = "INFANT"
        elif age <= 5:
            age_band = "PRESCHOOL"
        elif age <= 12:
            age_band = "SCHOOL_AGE"
        else:
            age_band = "OTHER"

        features[f"AGE_BAND_{age_band}"] = 1

    return features


def rows_to_dicts(df, evidence_meta=None, enriched=True):
    """
    Convert a complete DataFrame into feature dictionaries.

    Optimization:
    - Calculate antecedent IDs once.
    - Use records instead of iterrows().
    - Reuse antecedent IDs for every patient.
    """

    antecedent_ids = set()

    if enriched and isinstance(evidence_meta, dict):

        antecedent_ids = {
            str(key)
            for key, item in evidence_meta.items()
            if (
                isinstance(item, dict)
                and item.get("is_antecedent") is True
            )
        }

    records = df.to_dict(orient="records")

    return [
        row_to_features(
            row=row,
            evidence_meta=evidence_meta,
            enriched=enriched,
            antecedent_ids=antecedent_ids
        )
        for row in records
    ]
