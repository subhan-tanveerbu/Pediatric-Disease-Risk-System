
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from .features import rows_to_dicts


class FeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible feature transformer.

    Learns imputation, vocabulary and scaling parameters
    only from the data passed to fit().
    """

    def __init__(self, evidence_meta=None, enriched=True):
        self.evidence_meta = evidence_meta
        self.enriched = enriched

    def _prepare_dicts(self, df):
        dicts = rows_to_dicts(
            df,
            evidence_meta=self.evidence_meta,
            enriched=self.enriched
        )

        ages = [
            [d["AGE_YEARS"]]
            for d in dicts
        ]

        age_values = self.age_imputer_.transform(
            ages
        ).ravel()

        for d, age in zip(dicts, age_values):
            d["AGE_YEARS"] = float(age) / 12.0

        return dicts

    def fit(self, X, y=None):
        dicts = rows_to_dicts(
            X,
            evidence_meta=self.evidence_meta,
            enriched=self.enriched
        )

        ages = [
            [d["AGE_YEARS"]]
            for d in dicts
        ]

        self.age_imputer_ = SimpleImputer(
            strategy="median"
        )

        age_values = self.age_imputer_.fit_transform(
            ages
        ).ravel()

        for d, age in zip(dicts, age_values):
            d["AGE_YEARS"] = float(age) / 12.0

        self.vectorizer_ = DictVectorizer(
            sparse=True
        )

        X_vectorized = self.vectorizer_.fit_transform(
            dicts
        )

        self.scaler_ = StandardScaler(
            with_mean=False
        )

        self.scaler_.fit(X_vectorized)

        return self

    def transform(self, X):
        check_is_fitted(
            self,
            [
                "age_imputer_",
                "vectorizer_",
                "scaler_"
            ]
        )

        dicts = self._prepare_dicts(X)

        X_vectorized = self.vectorizer_.transform(
            dicts
        )

        return self.scaler_.transform(
            X_vectorized
        )
