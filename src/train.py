
"""
Leakage-safe training:
1. Tune using 5-fold stratified CV on training data.
2. Fit preprocessing separately inside each CV fold.
3. Select models using validation performance.
4. Refit the selected configuration on train + validation.
5. Evaluate on the official test split.
"""

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from .config import (
    RAW_DIR,
    MODEL_DIR,
    REPORT_DIR,
    RANDOM_STATE,
    AGE_MAX,
)
from .data_loader import read_split, load_metadata
from .preprocessing import FeatureTransformer
from .models import model_grids
from .metrics import high_risk_recall, evaluate


def _high_risk_scorer(y_true, y_pred):
    return high_risk_recall(y_true, y_pred)


def filter_pediatric(df):
    """Keep valid pathology records with age between 0 and 12 years."""

    df = df.copy()

    df["AGE"] = pd.to_numeric(df["AGE"], errors="coerce")
    df["PATHOLOGY"] = df["PATHOLOGY"].astype("string").str.strip()

    df = df.dropna(subset=["AGE", "PATHOLOGY"]).copy()
    df = df[df["AGE"].between(0, AGE_MAX)].copy()
    df = df[df["PATHOLOGY"] != ""].copy()

    return df.reset_index(drop=True)


def measure_end_to_end_latency(transformer, model, test, sample_n=100):
    """Measure feature extraction, transformation and prediction together."""

    sample_n = min(sample_n, len(test))

    if sample_n == 0:
        return float("nan")

    # Warm-up
    sample = test.iloc[[0]]
    X = transformer.transform(sample)
    model.predict(X)

    times = []

    for i in range(sample_n):
        row = test.iloc[[i]]

        start = time.perf_counter()

        X = transformer.transform(row)
        model.predict(X)

        times.append((time.perf_counter() - start) * 1000)

    return float(np.mean(times))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--cv-jobs",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
    )

    args = parser.parse_args()

    if args.cv_jobs < 1:
        raise ValueError("--cv-jobs must be at least 1.")

    # Separate output folder: old reports remain untouched.
    output_dir = REPORT_DIR / "leakage_fixed" / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Load dataset and evidence metadata.
    evidences, _ = load_metadata(RAW_DIR)

    train = read_split(RAW_DIR, "train", args.max_train_rows)
    valid = read_split(RAW_DIR, "validate")
    test = read_split(RAW_DIR, "test")

    # Pediatric filtering.
    train = filter_pediatric(train)
    valid = filter_pediatric(valid)
    test = filter_pediatric(test)

    for name, df in [
        ("train", train),
        ("validate", valid),
        ("test", test),
    ]:
        print(
            f"{name}: pediatric rows={len(df):,}, "
            f"classes={df['PATHOLOGY'].nunique()}"
        )

        if df.empty:
            raise ValueError(f"{name} split is empty after filtering.")

    y_train = train["PATHOLOGY"].astype(str).to_numpy()
    y_valid = valid["PATHOLOGY"].astype(str).to_numpy()
    y_test = test["PATHOLOGY"].astype(str).to_numpy()

    # Confirm that every training class supports 5-fold CV.
    class_support = pd.Series(y_train).value_counts()
    too_small = class_support[class_support < 5]

    if len(too_small):
        raise ValueError(
            "Some training classes have fewer than 5 records: "
            f"{too_small.to_dict()}"
        )

    grids = model_grids(RANDOM_STATE)

    if args.models:
        grids = {k: v for k, v in grids.items() if k in args.models}

        if not grids:
            raise ValueError("No matching model names found.")

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    results = []
    cv_rows = []

    # Run both feature strategies.
    for strategy, enriched in [
        ("baseline", False),
        ("engineered", True),
    ]:

        print("\n" + "=" * 60)
        print(f"FEATURE STRATEGY: {strategy.upper()}")
        print("=" * 60)

        for name, (estimator, grid) in grids.items():

            print(f"\nTuning {name} / {strategy}")

            # Preprocessing is now INSIDE the pipeline.
            # GridSearchCV clones and fits it independently in every fold.
            pipeline = Pipeline([
                (
                    "preprocessing",
                    FeatureTransformer(
                        evidences,
                        enriched=enriched,
                    ),
                ),
                ("classifier", estimator),
            ])

            search = GridSearchCV(
                estimator=pipeline,
                param_grid=grid,
                scoring={
                    "high_risk_recall": make_scorer(
                        _high_risk_scorer
                    ),
                    "accuracy": "accuracy",
                    "f1_weighted": "f1_weighted",
                },
                refit="high_risk_recall",
                cv=cv,
                n_jobs=args.cv_jobs,
                verbose=1,
                return_train_score=False,
                error_score="raise",
            )

            # Raw DataFrame goes into the pipeline.
            search.fit(train, y_train)

            print("Best parameters:", search.best_params_)
            print(
                "Best CV high-risk recall:",
                f"{search.best_score_:.4f}",
            )

            # Validation evaluation: no test-set selection.
            valid_pred = search.best_estimator_.predict(valid)
            valid_metrics = evaluate(y_valid, valid_pred)

            cv_mean = float(search.best_score_)
            cv_std = float(
                search.cv_results_[
                    "std_test_high_risk_recall"
                ][search.best_index_]
            )

            # Refit selected pipeline on train + validation.
            combined = pd.concat(
                [train, valid],
                ignore_index=True,
            )

            y_combined = combined["PATHOLOGY"].astype(str).to_numpy()

            final_pipeline = clone(search.best_estimator_)
            final_pipeline.fit(combined, y_combined)

            # Preserve the existing app's bundle interface.
            final_transformer = final_pipeline.named_steps["preprocessing"]
            final_model = final_pipeline.named_steps["classifier"]

            # End-to-end single-patient CPU latency.
            latency_ms = measure_end_to_end_latency(
                final_transformer,
                final_model,
                test,
            )

            # Official test evaluation.
            # Test results are reported, not used to select models.
            X_test = final_transformer.transform(test)
            test_pred = final_model.predict(X_test)

            test_metrics = evaluate(y_test, test_pred)

            print("Validation accuracy:", f"{valid_metrics['accuracy']:.4f}")
            print("Validation high-risk recall:",
                  f"{valid_metrics['high_risk_recall']:.4f}")
            print("Test accuracy:", f"{test_metrics['accuracy']:.4f}")
            print("Test high-risk recall:",
                  f"{test_metrics['high_risk_recall']:.4f}")
            print("End-to-end CPU latency:",
                  f"{latency_ms:.3f} ms")

            record = {
                "model": name,
                "feature_strategy": strategy,
                "best_params": json.dumps(search.best_params_),
                "cv_high_risk_recall_mean": cv_mean,
                "cv_high_risk_recall_std": cv_std,
                **{
                    f"validation_{k}": v
                    for k, v in valid_metrics.items()
                },
                **{
                    f"test_{k}": v
                    for k, v in test_metrics.items()
                },
                "end_to_end_cpu_single_row_latency_ms_mean": latency_ms,
                "test_high_risk_target_met":
                    test_metrics["high_risk_recall"] >= 0.92,
                "test_accuracy_target_met":
                    test_metrics["accuracy"] >= 0.85,
                "cpu_latency_target_met":
                    latency_ms <= 2000,
            }

            results.append(record)

            cv_rows.append({
                "model": name,
                "feature_strategy": strategy,
                "best_params": json.dumps(search.best_params_),
                "cv_high_risk_recall_mean": cv_mean,
                "cv_high_risk_recall_std": cv_std,
            })

            # Save with a new suffix so old artifacts are not overwritten.
            tag = f"{name}_{strategy}".lower()
            model_path = MODEL_DIR / f"{tag}_leakage_fixed.joblib"

            bundle = {
                "transformer": final_transformer,
                "model": final_model,
                "classes": list(final_model.classes_),
                "feature_strategy": strategy,
            }

            joblib.dump(bundle, model_path)

            print("Saved model:", model_path)

            # Save predictions in the separate corrected-results folder.
            pd.DataFrame({
                "y_true": y_test,
                "y_pred": test_pred,
            }).to_csv(
                output_dir / f"predictions_{tag}_leakage_fixed.csv",
                index=False,
            )

    # Save comparison tables separately from previous experiments.
    pd.DataFrame(results).to_csv(
        output_dir / "model_comparison.csv",
        index=False,
    )

    pd.DataFrame(cv_rows).to_csv(
        output_dir / "cross_validation.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("LEAKAGE-FIXED TRAINING COMPLETED")
    print("=" * 60)
    print("Reports:", output_dir)
    print("Models:", MODEL_DIR)
    print("Review validation metrics before selecting a model.")
    print("Test results are exploratory because the test split "
          "was inspected in earlier experiments.")


if __name__ == "__main__":
    main()
