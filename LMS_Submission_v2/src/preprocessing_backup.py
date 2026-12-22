from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from .features import rows_to_dicts

class FeatureTransformer:
    """Fit vocabulary and imputers on training data only."""
    def __init__(self, evidence_meta=None, enriched=True):
        self.evidence_meta = evidence_meta
        self.enriched = enriched
        self.vectorizer = DictVectorizer(sparse=True)
        self.age_imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler(with_mean=False)

    def fit_transform(self, df):
        dicts = rows_to_dicts(df, self.evidence_meta, self.enriched)
        ages = [[d["AGE_YEARS"]] for d in dicts]
        age_values = self.age_imputer.fit_transform(ages).ravel()
        for d, age in zip(dicts, age_values):
            d["AGE_YEARS"] = float(age) / 12.0
        X = self.vectorizer.fit_transform(dicts)
        return self.scaler.fit_transform(X)

    def transform(self, df):
        dicts = rows_to_dicts(df, self.evidence_meta, self.enriched)
        ages = [[d["AGE_YEARS"]] for d in dicts]
        age_values = self.age_imputer.transform(ages).ravel()
        for d, age in zip(dicts, age_values):
            d["AGE_YEARS"] = float(age) / 12.0
        X = self.vectorizer.transform(dicts)
        return self.scaler.transform(X)
