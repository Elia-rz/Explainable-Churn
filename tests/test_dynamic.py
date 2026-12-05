"""Coverage and split-safety checks for the full thesis model registry."""

import unittest
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from churn_thesis.data import FEATURES, NUMERIC_FEATURES, validate_features
from churn_thesis.dynamic_models import (
    METHODS, DCS_METHODS, FittedDynamicModel, create_pool,
    fit_pool, fit_selector, prepare_partition,
)
from test_modeling import synthetic_frame
from churn_thesis.dynamic_benchmark import benchmark_dynamic


class DynamicTests(unittest.TestCase):
    def test_all_16_selectors_fit_and_predict(self):
        self.assertEqual(len(METHODS), 16)
        self.assertEqual(len(DCS_METHODS), 7)
        frame = synthetic_frame(220)
        X = validate_features(frame)
        partition = prepare_partition(X.iloc[:180], frame.Churn.iloc[:180], 0.35, 0)
        definitions = {"trees": {"kind": "bagging_tree", "parameters": {"n_estimators": 10, "estimator__max_depth": 3}}}
        with threadpool_limits(limits=1):
            pool = fit_pool(create_pool("trees", definitions, 123), partition)
            for method in METHODS:
                with self.subTest(method=method):
                    selector = fit_selector(method, {}, pool, partition, 5, 123)
                    model = FittedDynamicModel(partition, pool, selector, method, "trees", FEATURES)
                    probabilities = model.predict_proba(X.iloc[180:])
                    self.assertTrue(np.isfinite(probabilities).all())
                    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
                    self.assertTrue(set(model.predict(X.iloc[180:])) <= {0, 1})

    def test_shared_partition_has_disjoint_rows_and_pool_only_scaling(self):
        frame = synthetic_frame()
        X = validate_features(frame)
        partition = prepare_partition(X, frame.Churn, 0.3, 0)
        self.assertFalse(set(partition.pool_positions) & set(partition.dsel_positions))
        mean = partition.preprocessor.named_transformers_["numeric"].named_steps["scale"].mean_
        expected = X.iloc[partition.pool_positions][NUMERIC_FEATURES].mean().to_numpy()
        np.testing.assert_allclose(mean, expected)

    def test_cyclic_pool_and_probability_disabled_svm_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Cyclic"):
            create_pool("a", {"a": {"kind": "heterogeneous", "members": ["a", "a"]}}, 0)
        with self.assertRaisesRegex(ValueError, "probability=True"):
            create_pool("svm", {"svm": {"kind": "bagging_svm", "parameters": {"estimator__probability": False}}}, 0)

    def test_parameter_grids_and_summary_use_cv_selection(self):
        config = {
            "description": "Small synthetic integration test", "seed": 0, "model_seed": 123,
            "test_fraction": 0.3, "dsel_fraction": 0.3, "cv_folds": 2, "neighbor_k": 5,
            "pools": ["trees", "forest"],
            "pool_definitions": {
                "trees": {"kind": "bagging_tree", "parameters": {"n_estimators": 5}},
                "forest": {"kind": "random_forest", "parameters": {"n_estimators": 5}},
            },
            "methods": {"KNOP": {"k": [3, 5]}, "DESClustering": {"n_clusters": [2, 3]}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            synthetic_frame(240).to_csv(tmp / "data.csv", index=False)
            (tmp / "config.json").write_text(json.dumps(config))
            with threadpool_limits(limits=1), redirect_stdout(io.StringIO()):
                benchmark_dynamic(tmp / "data.csv", tmp / "config.json", tmp / "run")
            result = pd.read_csv(tmp / "run/dynamic_results.csv")
            self.assertEqual(len(result), 8)
            self.assertTrue(result.test_status.eq("ok").all())
            selected = result.loc[result.selected_by_cv].iloc[0]
            self.assertAlmostEqual(selected.cv_mean_f1_label_1, result.cv_mean_f1_label_1.max())
            matrix = pd.read_csv(tmp / "run/test_f1_matrix.csv", index_col=0)
            # A matrix cell must use CV-selected settings, never max test F1.
            for (pool, method), group in result.groupby(["pool", "method"]):
                expected = group.sort_values("cv_mean_f1_label_1", ascending=False, kind="stable").iloc[0].test_f1_label_1
                self.assertAlmostEqual(matrix.loc[method, pool], expected)


if __name__ == "__main__":
    unittest.main()
