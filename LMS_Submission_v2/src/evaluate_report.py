
"""Generate leakage-fixed evaluation reports, confusion matrices,
per-class metrics, demographic analysis and end-to-end latency.
"""

from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)

from .config import RAW_DIR, MODEL_DIR, REPORT_DIR, AGE_MAX
from .data_loader import read_split
from .metrics import evaluate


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


def measure_latency(transformer, model, data, limit=500):
    """Measure preprocessing + classifier prediction per patient."""

    if len(data) == 0:
        return pd.DataFrame()

    sample = data.iloc[:min(limit, len(data))]

    # Warm-up
    X = transformer.transform(sample.iloc[[0]])
    model.predict(X)

    timings = []

    for i in range(len(sample)):
        row = sample.iloc[[i]]

        start = time.perf_counter()

        X = transformer.transform(row)
        model.predict(X)

        elapsed = (time.perf_counter() - start) * 1000
        timings.append(elapsed)

    return pd.DataFrame({"latency_ms": timings})


def demographic_analysis(test, predictions):
    subgroup = test.copy()
    subgroup["prediction"] = predictions

    subgroup["age_group"] = pd.cut(
        subgroup["AGE"],
        bins=[-1, 2, 5, 9, 12],
        labels=["0-2", "3-5", "6-9", "10-12"],
    )

    rows = []

    for column in ["SEX", "age_group"]:
        for group, part in subgroup.groupby(
            column, observed=False
        ):
            if len(part) == 0:
                continue

            metrics = evaluate(
                part["PATHOLOGY"].astype(str),
                part["prediction"],
            )

            rows.append({
                "attribute": column,
                "group": str(group),
                "n": len(part),
                **metrics,
            })

    return pd.DataFrame(rows)


def main():

    base = REPORT_DIR / "leakage_fixed"

    figures = base / "figures"
    tables = base / "tables"

    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    print("Loading test dataset...")

    test = filter_pediatric(
        read_split(RAW_DIR, "test")
    )

    print(
        f"Pediatric test rows: {len(test):,}"
    )

    model_paths = sorted(
        MODEL_DIR.glob("*_leakage_fixed.joblib")
    )

    if not model_paths:
        raise FileNotFoundError(
            "No leakage-fixed model artifacts found."
        )

    summary = []

    for path in model_paths:

        print("\n" + "=" * 60)
        print(f"Evaluating: {path.stem}")
        print("=" * 60)

        bundle = joblib.load(path)

        transformer = bundle["transformer"]
        model = bundle["model"]

        X = transformer.transform(test)
        y = test["PATHOLOGY"].astype(str).to_numpy()

        predictions = model.predict(X)

        labels = sorted(set(y) | set(predictions))

        # Confusion matrix
        cm = confusion_matrix(
            y,
            predictions,
            labels=labels,
        )

        fig, ax = plt.subplots(figsize=(16, 14))

        ConfusionMatrixDisplay(
            cm,
            display_labels=labels,
        ).plot(
            ax=ax,
            xticks_rotation=90,
            cmap="Blues",
            colorbar=False,
        )

        ax.set_title(f"Confusion Matrix: {path.stem}")

        fig.tight_layout()

        fig.savefig(
            figures / f"confusion_{path.stem}.png",
            dpi=160,
        )

        plt.close(fig)

        # Classification report
        report = classification_report(
            y,
            predictions,
            labels=labels,
            output_dict=True,
            zero_division=0,
        )

        pd.DataFrame(report).T.to_csv(
            tables / f"classification_report_{path.stem}.csv"
        )

        # Demographic analysis
        bias = demographic_analysis(test, predictions)

        bias.to_csv(
            tables / f"bias_{path.stem}.csv",
            index=False,
        )

        # End-to-end model latency
        latency = measure_latency(
            transformer,
            model,
            test,
        )

        if not latency.empty:

            latency.to_csv(
                tables / f"latency_{path.stem}.csv",
                index=False,
            )

            latency_stats = {
                "latency_mean_ms": latency["latency_ms"].mean(),
                "latency_median_ms": latency["latency_ms"].median(),
                "latency_p95_ms": latency["latency_ms"].quantile(0.95),
                "latency_max_ms": latency["latency_ms"].max(),
            }
        else:
            latency_stats = {}

        # Summary metrics
        metrics = evaluate(y, predictions)

        row = {
            "model": path.stem,
            **metrics,
            **latency_stats,
        }

        summary.append(row)

        print(
            f"Accuracy: {metrics['accuracy']:.4f}"
        )
        print(
            f"High-risk recall: {metrics['high_risk_recall']:.4f}"
        )

        if latency_stats:
            print(
                f"Mean latency: "
                f"{latency_stats['latency_mean_ms']:.4f} ms"
            )

    # Overall summary
    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        tables / "evaluation_summary.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("LEAKAGE-FIXED EVALUATION COMPLETED")
    print("=" * 60)

    print(summary_df.to_string(index=False))

    print(f"\nFigures: {figures}")
    print(f"Tables: {tables}")


if __name__ == "__main__":
    main()
