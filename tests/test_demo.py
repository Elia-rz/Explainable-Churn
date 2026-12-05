"""Ensure the public demo is reproducible and accepted by the input schema."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from churn_thesis.data import FEATURES, load_training_data

script = Path(__file__).resolve().parents[1] / "scripts/make_demo_data.py"
spec = importlib.util.spec_from_file_location("make_demo_data", script)
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


class DemoTests(unittest.TestCase):
    def test_generator_is_reproducible_and_matches_schema(self):
        frame = demo.generate_customers(240, 42)
        pd.testing.assert_frame_equal(frame, demo.generate_customers(240, 42))
        self.assertTrue(frame.User_ID.str.startswith("SYN").all())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.csv"
            frame.to_csv(path, index=False)
            original, X, y = load_training_data(path)
            self.assertEqual(len(original), 240)
            self.assertEqual(set(X.columns), set(FEATURES))
            self.assertEqual(set(y.unique()), {0, 1})

    def test_committed_demo_contains_only_synthetic_identifiers(self):
        path = script.parents[1] / "data/demo/synthetic_customers.csv"
        frame = pd.read_csv(path)
        self.assertEqual(len(frame), 600)
        self.assertTrue(frame.User_ID.str.fullmatch(r"SYN\d{5}").all())
