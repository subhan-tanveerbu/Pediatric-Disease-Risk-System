
"""Global permutation importance and local evidence-level explanations."""

import numpy as np
import pandas as pd
import joblib

from .config import RAW_DIR, MODEL_DIR, REPORT_DIR, AGE_MAX
from .data_loader import read_split
from .metrics import high_risk_recall


def filter_pediatric(df):
    df = df.copy()

    df["AGE"] = pd.to_numeric(df["AGE"], errors="coerce")
    df["PATHOLOGY"] = df["PATHOLOGY"].astype("string").str.strip()

    df = df.dropna(subset=["AGE", "PATHOLOGY"])

    df = df[
        (df["AGE"] >= 0)
        & (df["AGE"] <= AGE_MAX)
        & (df["PATHOLOGY"] != "")
    ].copy()

    return df.reset_index(drop=True)


def calculate_permutation_importance(
    transformer,
    model,
    X,
    y,
    random_state=42,
):
    """Measure the drop in high-risk recall after feature permutation."""

    rng = np.random.default_rng(random_state)

    baseline_predictions = model.predict(X)
    baseline_score = high_risk_recall(y, baseline_predictions)

    feature_names = transformer.vectorizer_.get_feature_names_out()

    if len(feature_names) != X.shape[1]:
        raise ValueError("Feature names and transformed matrix do not match.")

    rows = []

    for j, feature in enumerate(feature_names):

        X_permuted = X.tolil(copy=True)

        column = np.asarray(
            X.getcol(j).toarray()
        ).ravel()

        X_permuted[:, j] = rng.permutation(column).reshape(-1, 1)

        predictions = model.predict(X_permuted.tocsr())

        permuted_score = high_risk_recall(y, predictions)

        rows.append({
            "feature": feature,
            "baseline_high_risk_recall": baseline_score,
            "permuted_high_risk_recall": permuted_score,
            "high_risk_recall_drop": baseline_score - permuted_score,
        })

    return pd.DataFrame(rows).sort_values(
        "high_risk_recall_drop",
        ascending=False,
    )


def main():

    output_dir = REPORT_DIR / "leakage_fixed" / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Validation data is used instead of the previously inspected test split.
    validation = filter_pediatric(
        read_split(RAW_DIR, "validate")
    )

    sample = validation.sample(
        n=min(2000, len(validation)),
        random_state=42,
    ).reset_index(drop=True)

    y = sample["PATHOLOGY"].astype(str).to_numpy()

    # Main candidate: LinearSVC Baseline.
    model_path = (
        MODEL_DIR / "linearsvc_baseline_leakage_fixed.joblib"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {model_path}"
        )

    print("Loading LinearSVC Baseline...")

    bundle = joblib.load(model_path)

    transformer = bundle["transformer"]
    model = bundle["model"]

    print("Transforming validation sample...")

    X = transformer.transform(sample)

    print(f"Validation sample: {len(sample)}")
    print(f"Features: {X.shape[1]}")

    print("Calculating permutation importance...")
    print("This may take some time.")

    importance = calculate_permutation_importance(
        transformer,
        model,
        X,
        y,
    )

    output_file = (
        output_dir / "permutation_importance_linearsvc_baseline.csv"
    )

    importance.to_csv(output_file, index=False)

    print("\nTop 30 important features:")

    print(
        importance.head(30).to_string(index=False)
    )

    print(f"\nSaved: {output_file}")

    print(
        "\nInterpretation: A larger positive recall drop "
        "indicates greater importance for high-risk detection "
        "on this validation sample. This does not establish causality."
    )


if __name__ == "__main__":
    main()
