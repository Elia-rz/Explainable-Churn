"""Model factories and a cloneable KNOP estimator with held-out selection data."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted

from .data import build_preprocessor


class KNOPClassifier(ClassifierMixin, BaseEstimator):
    """DESlib KNOP over bagged trees, with a separate DSEL subset at every fit.

    Within each CV training fold, split raw rows into pool training and dynamic
    selection data. Fit preprocessing and the classifier pool on pool rows only.
    Fit KNOP competence estimation on transformed DSEL rows. The outer CV
    validation fold and final test set are never used by these fit operations.
    """

    def __init__(self, n_estimators=75, max_depth=8, min_samples_leaf=2,
                 k=7, dsel_fraction=0.3, random_state=0):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.k = k
        self.dsel_fraction = dsel_fraction
        self.random_state = random_state

    def fit(self, X, y):
        from deslib.des import KNOP

        positions = np.arange(len(X))
        pool_idx, dsel_idx = train_test_split(
            positions, test_size=self.dsel_fraction,
            random_state=self.random_state, stratify=np.asarray(y),
        )
        if len(dsel_idx) <= self.k:
            raise ValueError("DSEL must contain more rows than k; reduce k or provide more data.")
        self.pool_indices_ = pool_idx
        self.dsel_indices_ = dsel_idx
        self.preprocessor_ = build_preprocessor()
        pool_X = self.preprocessor_.fit_transform(X.iloc[pool_idx])
        dsel_X = self.preprocessor_.transform(X.iloc[dsel_idx])
        labels = np.asarray(y)
        self.pool_ = BaggingClassifier(
            estimator=DecisionTreeClassifier(
                max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                random_state=self.random_state,
            ),
            n_estimators=self.n_estimators, random_state=self.random_state, n_jobs=1,
        ).fit(pool_X, labels[pool_idx])
        self.selector_ = KNOP(
            pool_classifiers=self.pool_, k=self.k,
            random_state=self.random_state, n_jobs=1,
        ).fit(dsel_X, labels[dsel_idx])
        self.classes_ = self.selector_.classes_
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def predict(self, X):
        check_is_fitted(self, "selector_")
        return self.selector_.predict(self.preprocessor_.transform(X))

    def predict_proba(self, X):
        check_is_fitted(self, "selector_")
        return self.selector_.predict_proba(self.preprocessor_.transform(X))


def build_model(name: str, seed: int):
    """Construct a fresh estimator; no input is transformed at module import."""
    if name == "knop":
        return KNOPClassifier(random_state=seed)
    factories = {
        "dummy": lambda: DummyClassifier(strategy="prior"),
        "logistic_regression": lambda: LogisticRegression(max_iter=3000, random_state=seed),
        "decision_tree": lambda: DecisionTreeClassifier(random_state=seed),
        "random_forest": lambda: RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=1),
        "bagging_tree": lambda: BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=seed),
            n_estimators=75, random_state=seed, n_jobs=1,
        ),
        "naive_bayes": lambda: GaussianNB(),
        "knn": lambda: KNeighborsClassifier(),
        "svm": lambda: SVC(probability=True, random_state=seed),
    }
    if name not in factories:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted([*factories, 'knop'])}.")
    return Pipeline([("preprocess", build_preprocessor()), ("model", factories[name]())])
