
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC


def model_grids(seed=42):
    return {
        "LogisticRegression": (
            LogisticRegression(
                max_iter=1000,
                tol=1e-3,
                class_weight="balanced",
                solver="saga",
                random_state=seed
            ),
            {
                "classifier__C": [0.1, 1.0]
            }
        ),

        "DecisionTree": (
            DecisionTreeClassifier(
                class_weight="balanced",
                random_state=seed
            ),
            {
                "classifier__max_depth": [12, 25],
                "classifier__min_samples_leaf": [5, 15]
            }
        ),

        "RandomForest": (
            RandomForestClassifier(
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=1
            ),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [20, None],
                "classifier__max_features": ["sqrt"],
                "classifier__min_samples_leaf": [3]
            }
        ),

        "LinearSVC": (
            LinearSVC(
                class_weight="balanced",
                random_state=seed,
                dual="auto",
                max_iter=3000,
                tol=1e-3
            ),
            {
                "classifier__C": [0.1, 1.0]
            }
        )
    }
