
import joblib
import numpy as np

from .config import MODEL_DIR
from .features import parse_evidences
from .risk import risk_label


def load_bundle(model_path=None):
    """Load a trained leakage-fixed model bundle."""

    if model_path is None:
        candidates = sorted(
            MODEL_DIR.glob("*_leakage_fixed.joblib")
        )

        if not candidates:
            raise FileNotFoundError(
                "No leakage-fixed model found. "
                "Run python -m src.train first."
            )

        model_path = candidates[0]

    return joblib.load(model_path)


def _target_score(model, X, target):
    """Get the selected class probability or decision score."""

    classes = list(model.classes_)
    target_index = classes.index(target)

    if hasattr(model, "predict_proba"):
        return float(
            model.predict_proba(X)[0, target_index]
        )

    scores = np.asarray(model.decision_function(X))

    if scores.ndim == 1:
        if len(classes) == 2:
            return float(
                scores[0] if target_index == 1 else -scores[0]
            )
        return float(scores[0])

    return float(scores[0, target_index])


def predict_patient(patient, bundle):
    """Predict disease and calculate local evidence ablation."""

    import pandas as pd

    row = pd.DataFrame([patient])

    transformer = bundle["transformer"]
    model = bundle["model"]

    X = transformer.transform(row)

    prediction = str(model.predict(X)[0])

    # Probabilities are available only for supported classifiers.
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)[0]

        confidence = float(np.max(probabilities))

        class_probabilities = {
            str(c): float(p)
            for c, p in zip(model.classes_, probabilities)
        }
    else:
        confidence = None
        class_probabilities = {}

    # Parse the reported evidence safely.
    tokens = parse_evidences(
        patient.get("EVIDENCES", [])
    )

    base_score = _target_score(
        model, X, prediction
    )

    impacts = []

    # Remove one evidence occurrence at a time.
    for index, token in enumerate(tokens):

        altered = dict(patient)

        altered["EVIDENCES"] = (
            tokens[:index] + tokens[index + 1:]
        )

        altered_row = pd.DataFrame([altered])

        altered_X = transformer.transform(altered_row)

        changed_score = _target_score(
            model,
            altered_X,
            prediction,
        )

        impacts.append({
            "evidence": token,
            "score_drop": float(
                base_score - changed_score
            ),
        })

    impacts.sort(
        key=lambda item: item["score_drop"],
        reverse=True,
    )

    return {
        "disease": prediction,
        "risk": risk_label(prediction),
        "confidence": confidence,
        "class_probabilities": class_probabilities,
        "local_evidence_impacts": impacts[:3],
    }
