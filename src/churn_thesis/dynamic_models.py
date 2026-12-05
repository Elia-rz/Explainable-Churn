"""Thesis dynamic-selection registry and shared, fold-local training components."""

from dataclasses import dataclass
import inspect

import numpy as np
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from deslib.dcs import OLA, MCB, APriori, APosteriori, LCA, MLA, Rank
from deslib.des import (
    KNORAU, KNORAE, DESP, KNOP, DESClustering, DESKNN, DESMI, DESKL, METADES,
)

from .data import build_preprocessor


METHODS = {
    "OLA": OLA, "MCB": MCB, "APriori": APriori, "APosteriori": APosteriori,
    "LCA": LCA, "MLA": MLA, "Rank": Rank,
    "KNORA-U": KNORAU, "KNORA-E": KNORAE, "DES-P": DESP, "KNOP": KNOP,
    "DESClustering": DESClustering, "DESKNN": DESKNN,
    "DESMI": DESMI, "DESKL": DESKL, "META-DES": METADES,
}
DCS_METHODS = {"OLA", "MCB", "APriori", "APosteriori", "LCA", "MLA", "Rank"}


@dataclass
class TrainingPartition:
    preprocessor: object
    pool_X: np.ndarray
    pool_y: np.ndarray
    dsel_X: np.ndarray
    dsel_y: np.ndarray
    pool_positions: np.ndarray
    dsel_positions: np.ndarray


def prepare_partition(X, y, dsel_fraction, split_seed):
    """Split raw training rows before learning any preprocessing parameters."""
    pool_pos, dsel_pos = train_test_split(
        np.arange(len(X)), test_size=dsel_fraction,
        random_state=split_seed, stratify=np.asarray(y),
    )
    transform = build_preprocessor()
    pool_X = transform.fit_transform(X.iloc[pool_pos])
    dsel_X = transform.transform(X.iloc[dsel_pos])
    labels = np.asarray(y)
    return TrainingPartition(transform, pool_X, labels[pool_pos], dsel_X,
                             labels[dsel_pos], pool_pos, dsel_pos)


def create_pool(name, definitions, seed, ancestry=()):
    """Build homogeneous ensembles or the thesis's heterogeneous estimator list.

    Definitions are declarative sklearn parameters, never executable code.
    Heterogeneous members can themselves be ensembles, matching the appendix.
    """
    if name in ancestry:
        raise ValueError(f"Cyclic pool definition: {name}")
    if name not in definitions:
        raise ValueError(f"Missing pool definition: {name}")
    definition = definitions[name]
    kind = definition["kind"]
    parameters = definition.get("parameters", {})
    if kind == "heterogeneous":
        members = definition.get("members", [])
        if len(members) < 2 or parameters:
            raise ValueError("A heterogeneous pool needs at least two members and no sklearn parameters.")
        estimators = [create_pool(member, definitions, seed, (*ancestry, name)) for member in members]
        if any(isinstance(estimator, list) for estimator in estimators):
            raise ValueError("Nested heterogeneous lists are not supported; ensemble members are supported.")
        return estimators
    factories = {
        "bagging_tree": lambda: BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=seed),
            n_estimators=10, random_state=seed, n_jobs=1),
        "random_forest": lambda: RandomForestClassifier(n_estimators=30, random_state=seed, n_jobs=1),
        "bagging_svm": lambda: BaggingClassifier(
            estimator=SVC(probability=True, random_state=seed),
            n_estimators=5, max_samples=0.6, random_state=seed, n_jobs=1),
        "bagging_knn": lambda: BaggingClassifier(
            estimator=KNeighborsClassifier(n_neighbors=5),
            n_estimators=10, random_state=seed, n_jobs=1),
        "bagging_logistic": lambda: BaggingClassifier(
            estimator=LogisticRegression(max_iter=3000, random_state=seed),
            n_estimators=10, random_state=seed, n_jobs=1),
        "knn": lambda: KNeighborsClassifier(n_neighbors=5),
    }
    if kind not in factories:
        raise ValueError(f"Unknown pool kind: {kind}")
    estimator = factories[kind]().set_params(**parameters)
    if kind == "bagging_svm" and not estimator.estimator.probability:
        raise ValueError("SVM pool members need probability=True to support every thesis selector.")
    return estimator


def fit_pool(pool, partition):
    if isinstance(pool, list):
        for member in pool:
            member.fit(partition.pool_X, partition.pool_y)
    else:
        pool.fit(partition.pool_X, partition.pool_y)
    return pool


def selector_parameters(method, parameters, neighbor_k, seed):
    if method not in METHODS:
        raise ValueError(f"Unknown selector: {method}")
    signature = inspect.signature(METHODS[method]).parameters
    unknown = set(parameters) - set(signature)
    if unknown:
        raise ValueError(f"Unsupported parameters for {method}: {sorted(unknown)}")
    forbidden = {"pool_classifiers", "random_state", "n_jobs", "DSEL_perc"} & set(parameters)
    if forbidden:
        raise ValueError(f"Shared experiment settings cannot be overridden: {sorted(forbidden)}")
    settings = {"random_state": seed, "n_jobs": 1}
    if "k" in signature:
        settings["k"] = neighbor_k
    settings.update(parameters)
    return settings


def fit_selector(method, parameters, pool, partition, neighbor_k, seed):
    options = selector_parameters(method, parameters, neighbor_k, seed)
    k = options.get("k")
    if k is not None and not 1 <= k < len(partition.dsel_y):
        raise ValueError("Selector k must be positive and smaller than the DSEL row count.")
    selector = METHODS[method](pool_classifiers=pool, **options)
    selector.fit(partition.dsel_X, partition.dsel_y)
    return selector


class FittedDynamicModel:
    """Raw-feature prediction wrapper for a fitted selector and preprocessor.

    Saved artifacts work with the existing predict and explain commands.
    Shared components are trained once per fold/pool, then held fixed while
    selectors are compared. No test rows are used to prepare these components.
    """

    def __init__(self, partition, pool, selector, method, pool_name, features):
        self.preprocessor_ = partition.preprocessor
        self.pool_ = pool
        self.selector_ = selector
        self.method = method
        self.pool_name = pool_name
        self.classes_ = selector.classes_
        self.feature_names_in_ = np.asarray(features, dtype=object)
        self.n_features_in_ = len(features)

    def predict(self, X):
        return self.selector_.predict(self.preprocessor_.transform(X))

    def predict_proba(self, X):
        return self.selector_.predict_proba(self.preprocessor_.transform(X))
