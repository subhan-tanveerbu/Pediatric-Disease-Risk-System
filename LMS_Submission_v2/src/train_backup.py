
"""
Tune on train only (5-fold CV), choose using validation,
then evaluate final models on the official test split.
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import make_scorer
from sklearn.base import clone

from .config import (
    RAW_DIR,
    MODEL_DIR,
    REPORT_DIR,
    RANDOM_STATE,
    AGE_MAX
)

from .data_loader import read_split, load_metadata
from .preprocessing import FeatureTransformer
from .models import model_grids
from .metrics import high_risk_recall, evaluate


def _high_risk_scorer(y, pred):
    return high_risk_recall(y, pred)


def main():

    # ==========================================
    # 1. ARGUMENTS
    # ==========================================

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--max-train-rows",
        type=int,
        default=None,
        help="Optional reproducible development cap; use full data for final experiments."
    )

    ap.add_argument(
        "--cv-jobs",
        type=int,
        default=1
    )

    ap.add_argument(
        "--models",
        nargs="*",
        default=None
    )

    args = ap.parse_args()

    # ==========================================
    # 2. CREATE OUTPUT DIRECTORIES
    # ==========================================

    MODEL_DIR.mkdir(exist_ok=True, parents=True)

    (REPORT_DIR / "tables").mkdir(
        exist_ok=True,
        parents=True
    )

    # ==========================================
    # 3. LOAD METADATA AND DATASETS
    # ==========================================

    evidences, _ = load_metadata(RAW_DIR)

    train = read_split(
        RAW_DIR,
        "train",
        args.max_train_rows
    )

    valid = read_split(
        RAW_DIR,
        "validate"
    )

    test = read_split(
        RAW_DIR,
        "test"
    )

    # ==========================================
    # 4. FILTER PEDIATRIC DATA
    # ==========================================

    for name, df in [
        ("train", train),
        ("validate", valid),
        ("test", test)
    ]:

        df["AGE"] = pd.to_numeric(
            df["AGE"],
            errors="coerce"
        )

        df.dropna(
            subset=["PATHOLOGY"],
            inplace=True
        )

        df.drop(
            df[df["AGE"] > AGE_MAX].index,
            inplace=True
        )

        print(
            f"{name}: pediatric rows={len(df):,}, "
            f"classes={df.PATHOLOGY.nunique()}"
        )

    # Official test data is not used for tuning or model selection.
    results = []
    cv_rows = []

    # ==========================================
    # 5. LOAD MODEL GRIDS
    # ==========================================

    grids = model_grids(RANDOM_STATE)

    if args.models:

        grids = {
            k: v
            for k, v in grids.items()
            if k in args.models
        }

        if not grids:
            raise ValueError(
                "No matching models found. Check the model names."
            )

    # ==========================================
    # 6. FEATURE STRATEGIES
    # ==========================================

    for strategy, enriched in [
        ("baseline", False),
        ("engineered", True)
    ]:

        print("\n" + "=" * 60)
        print(f"FEATURE STRATEGY: {strategy.upper()}")
        print("=" * 60)

        # --------------------------------------
        # 6.1 Prepare training and validation
        # --------------------------------------

        transformer = FeatureTransformer(
            evidences,
            enriched=enriched
        )

        X_train = transformer.fit_transform(train)

        X_valid = transformer.transform(valid)

        y_train = (
            train["PATHOLOGY"]
            .astype(str)
            .to_numpy()
        )

        y_valid = (
            valid["PATHOLOGY"]
            .astype(str)
            .to_numpy()
        )

        y_test = (
            test["PATHOLOGY"]
            .astype(str)
            .to_numpy()
        )

        # --------------------------------------
        # 6.2 Check minimum class support
        # --------------------------------------

        class_support = pd.Series(
            y_train
        ).value_counts()

        too_small = class_support[
            class_support < 5
        ]

        if len(too_small):

            raise ValueError(
                "Cannot perform required 5-fold stratified CV: "
                "pediatric training class(es) have fewer than "
                f"5 samples: {too_small.to_dict()}. "
                "Report this dataset limitation; do not "
                "duplicate or fabricate records."
            )

        # ======================================
        # 7. CROSS-VALIDATION CONFIGURATION
        # ======================================

        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=RANDOM_STATE
        )

        # ======================================
        # 8. PREPARE FINAL DATA ONCE
        # ======================================

        print(
            f"\nPreparing final training matrices "
            f"for {strategy} strategy..."
        )

        # Combine training and validation data.
        # This happens only once per feature strategy.

        combined = pd.concat(
            [train, valid],
            ignore_index=True
        )

        # Fit final transformer only once.

        final_transformer = FeatureTransformer(
            evidences,
            enriched=enriched
        )

        X_combined = final_transformer.fit_transform(
            combined
        )

        # Transform official test data only once.

        X_final_test = final_transformer.transform(
            test
        )

        y_combined = (
            combined["PATHOLOGY"]
            .astype(str)
            .to_numpy()
        )

        print(
            f"Final training matrix shape: {X_combined.shape}"
        )

        print(
            f"Final test matrix shape: {X_final_test.shape}"
        )

        # ======================================
        # 9. MODEL TRAINING AND TUNING
        # ======================================

        for name, (estimator, grid) in grids.items():

            print("\n" + "-" * 55)
            print(f"Tuning {name} / {strategy}")
            print("-" * 55)

            search = GridSearchCV(

                estimator,

                grid,

                scoring={
                    "high_risk_recall": make_scorer(
                        _high_risk_scorer
                    ),

                    "accuracy": "accuracy",

                    "f1_weighted": "f1_weighted"
                },

                refit="high_risk_recall",

                cv=cv,

                n_jobs=args.cv_jobs,

                verbose=1,

                return_train_score=False,

                error_score="raise"
            )

            # ----------------------------------
            # 9.1 Run 5-fold Grid Search
            # ----------------------------------

            search.fit(
                X_train,
                y_train
            )

            print(
                f"\nBest parameters for {name}:"
            )

            print(search.best_params_)

            print(
                f"Best CV high-risk recall: "
                f"{search.best_score_:.4f}"
            )

            # ----------------------------------
            # 9.2 Validation Evaluation
            # ----------------------------------

            valid_pred = (
                search.best_estimator_
                .predict(X_valid)
            )

            valid_metrics = evaluate(
                y_valid,
                valid_pred
            )

            cv_mean = float(
                search.best_score_
            )

            cv_std = float(
                search.cv_results_[
                    "std_test_high_risk_recall"
                ][search.best_index_]
            )

            # ==================================
            # 10. FINAL MODEL FITTING
            # ==================================

            print(
                f"\nFinal fitting: {name} / {strategy}"
            )

            # Reuse the already prepared final matrices.
            # No repeated feature extraction here.

            final_model = clone(
                search.best_estimator_
            )

            final_model.fit(
                X_combined,
                y_combined
            )

            # ==================================
            # 11. INFERENCE LATENCY
            # ==================================

            start = time.perf_counter()

            sample_n = min(
                100,
                len(test)
            )

            for i in range(sample_n):

                final_model.predict(
                    X_final_test[i]
                )

            latency_ms = (
                (time.perf_counter() - start)
                / sample_n
                * 1000
            )

            # ==================================
            # 12. TEST EVALUATION
            # ==================================

            test_pred = final_model.predict(
                X_final_test
            )

            test_metrics = evaluate(
                y_test,
                test_pred
            )

            print(
                f"\nTest accuracy: "
                f"{test_metrics['accuracy']:.4f}"
            )

            print(
                f"Test high-risk recall: "
                f"{test_metrics['high_risk_recall']:.4f}"
            )

            print(
                f"Average prediction latency: "
                f"{latency_ms:.2f} ms"
            )

            # ==================================
            # 13. SAVE RESULTS
            # ==================================

            record = {

                "model": name,

                "feature_strategy": strategy,

                "best_params": search.best_params_,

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

                "cpu_batch_1_latency_ms_mean": latency_ms,

                "test_high_risk_target_met":
                    test_metrics["high_risk_recall"] >= 0.92,

                "test_accuracy_target_met":
                    test_metrics["accuracy"] >= 0.85,

                "cpu_latency_target_met":
                    latency_ms <= 2000
            }

            results.append(record)

            cv_rows.append({

                "model": name,

                "feature_strategy": strategy,

                "best_params": json.dumps(
                    search.best_params_
                ),

                "cv_high_risk_recall_mean": cv_mean,

                "cv_high_risk_recall_std": cv_std
            })

            # ==================================
            # 14. SAVE TRAINED MODEL
            # ==================================

            tag = f"{name}_{strategy}".lower()

            model_path = (
                MODEL_DIR / f"{tag}.joblib"
            )

            joblib.dump(

                {
                    "transformer": final_transformer,

                    "model": final_model,

                    "classes": list(
                        final_model.classes_
                    ),

                    "feature_strategy": strategy
                },

                model_path
            )

            print(
                f"Saved model: {model_path}"
            )

            # ==================================
            # 15. SAVE PREDICTIONS
            # ==================================

            prediction_path = (
                REPORT_DIR
                / "tables"
                / f"predictions_{tag}.csv"
            )

            pd.DataFrame({

                "y_true": y_test,

                "y_pred": test_pred

            }).to_csv(
                prediction_path,
                index=False
            )

    # ==========================================
    # 16. SAVE FINAL COMPARISON TABLES
    # ==========================================

    pd.DataFrame(results).to_csv(

        REPORT_DIR
        / "tables"
        / "model_comparison.csv",

        index=False
    )

    pd.DataFrame(cv_rows).to_csv(

        REPORT_DIR
        / "tables"
        / "cross_validation.csv",

        index=False
    )

    # ==========================================
    # 17. COMPLETION
    # ==========================================

    print("\n" + "=" * 60)

    print("TRAINING COMPLETED")

    print("=" * 60)

    print(
        "Inspect reports/tables/model_comparison.csv"
    )

    print(
        "Inspect reports/tables/cross_validation.csv"
    )

    print(
        "No target is assumed achieved."
    )


if __name__ == "__main__":

    main()
