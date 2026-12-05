"""Behavior checks for leakage boundaries, user splits, and inference schema."""

import tempfile
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from churn_thesis.data import (
    CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_preprocessor,
    load_training_data, validate_features,
)
from churn_thesis.models import KNOPClassifier, build_model


def synthetic_frame(n=160):
    rng = np.random.default_rng(13)
    frame = pd.DataFrame({col: rng.normal(size=n) for col in NUMERIC_FEATURES})
    frame["Phone_Operator"] = rng.choice(["A", "B"], size=n)
    frame["RFM_Level"] = rng.choice(["Top", "Middle", "Low"], size=n)
    frame["User_ID"] = np.arange(n)
    frame["Gender"] = np.nan
    frame["Churn"] = (frame[NUMERIC_FEATURES[0]] + rng.normal(scale=0.4, size=n) > 0).astype(int)
    return frame


class ModelingTests(unittest.TestCase):
    def test_schema_excludes_id_target_gender(self):
        X = validate_features(synthetic_frame())
        self.assertEqual(X.shape[1], 17)
        self.assertFalse({"User_ID", "Churn", "Gender"} & set(X.columns))

    def test_duplicate_users_are_rejected(self):
        frame = synthetic_frame()
        frame.loc[1, "User_ID"] = frame.loc[0, "User_ID"]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "data.csv"
            frame.to_csv(p, index=False)
            with self.assertRaisesRegex(ValueError, "unique User_ID"):
                load_training_data(p)

    def test_invalid_features_are_rejected(self):
        frame = synthetic_frame()
        with self.assertRaisesRegex(ValueError, "Missing required feature"):
            validate_features(frame.drop(columns=[NUMERIC_FEATURES[0]]))
        frame[NUMERIC_FEATURES[0]] = "invalid"
        with self.assertRaisesRegex(ValueError, "nonnumeric"):
            validate_features(frame)

    def test_transform_does_not_learn_from_test_or_unseen_category(self):
        X = validate_features(synthetic_frame())
        training, test = X.iloc[:120].copy(), X.iloc[120:].copy()
        pre = build_preprocessor().fit(training)
        scaler = pre.named_transformers_["numeric"].named_steps["scale"]
        mean_before = scaler.mean_.copy()
        test[NUMERIC_FEATURES] = 1_000_000.0
        test[CATEGORICAL_FEATURES] = "unseen_category"
        result = pre.transform(test)
        np.testing.assert_array_equal(scaler.mean_, mean_before)
        self.assertEqual(result.shape[0], len(test))
        np.testing.assert_allclose(mean_before, training[NUMERIC_FEATURES].mean().to_numpy())

    def test_knop_pool_and_selection_are_disjoint(self):
        frame = synthetic_frame()
        X = validate_features(frame)
        with threadpool_limits(limits=1):
            model = KNOPClassifier(n_estimators=7, max_depth=3, k=5, random_state=0).fit(X, frame["Churn"])
            prob = model.predict_proba(X.iloc[:6])
        self.assertFalse(set(model.pool_indices_) & set(model.dsel_indices_))
        self.assertEqual(len(model.pool_indices_) + len(model.dsel_indices_), len(X))
        expected = X.iloc[model.pool_indices_][NUMERIC_FEATURES].mean().to_numpy()
        actual = model.preprocessor_.named_transformers_["numeric"].named_steps["scale"].mean_
        np.testing.assert_allclose(actual, expected)
        np.testing.assert_allclose(prob.sum(axis=1), 1.0)

    def test_pipeline_imputes_missing_features_at_inference(self):
        frame = synthetic_frame()
        X = validate_features(frame)
        model = build_model("logistic_regression", 0).fit(X, frame["Churn"])
        sample = X.iloc[:4].copy()
        sample.loc[:, NUMERIC_FEATURES[0]] = np.nan
        sample.loc[:, CATEGORICAL_FEATURES[0]] = np.nan
        self.assertTrue(np.isfinite(model.predict_proba(sample)).all())


if __name__ == "__main__":
    unittest.main()
