"""Local LIME explanations over raw features with explicit categorical decoding."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

from .data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, validate_features
from .workflow import write_json


def explain(model_path, input_path, background_path, output_path, row=0, samples=2000, seed=0):
    """Explain a single row; fit the explanation distribution on training rows only.

    The CSV background must be the training-only reference saved by train().
    Categorical columns are integer-coded for LIME and decoded before calling
    the fitted model, so perturbed category codes are not treated as numbers.
    """
    if samples < 100:
        raise ValueError("Use at least 100 LIME perturbation samples.")
    background = validate_features(pd.read_csv(background_path))
    inputs = validate_features(pd.read_csv(input_path))
    if not 0 <= row < len(inputs):
        raise ValueError("Explanation row is outside the input data.")
    out = Path(output_path)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Explanation folder is not empty; choose a new folder.")
    model = joblib.load(model_path)
    preprocessor = model.named_steps["preprocess"] if hasattr(model, "named_steps") else model.preprocessor_
    imputation = preprocessor.named_transformers_["numeric"].named_steps["impute"].statistics_
    fitted_medians = dict(zip(NUMERIC_FEATURES, imputation))
    codes = {}
    categorical_indices = []
    encoded = background.copy()
    instance = inputs.iloc[[row]].copy()
    for index, name in enumerate(FEATURES):
        if name in CATEGORICAL_FEATURES:
            values = sorted(background[name].dropna().unique().tolist())
            # Reserve explicit states for missing values and unseen categories.
            missing_token = "__LIME_MISSING__"
            unseen_token = "__LIME_UNSEEN__"
            if missing_token in values or unseen_token in values:
                raise ValueError("Category collides with a reserved LIME token.")
            values += [missing_token, unseen_token]
            codes[index] = values
            categorical_indices.append(index)
            lookup = {value: code for code, value in enumerate(values)}
            encoded[name] = background[name].fillna(missing_token).map(lookup).astype(float)
            value = instance.iloc[0][name]
            key = missing_token if pd.isna(value) else value
            instance[name] = float(lookup.get(key, lookup[unseen_token]))
        else:
            median = float(fitted_medians[name])
            if not np.isfinite(median):
                raise ValueError(f"No usable training background values for {name}.")
            encoded[name] = background[name].fillna(median)
            instance[name] = instance[name].fillna(median)

    def predict_decoded(array):
        frame = pd.DataFrame(np.asarray(array), columns=FEATURES)
        for index, values in codes.items():
            name = FEATURES[index]
            categories = np.asarray(values, dtype=object)[np.rint(frame[name]).astype(int)]
            frame[name] = [np.nan if value == "__LIME_MISSING__" else value for value in categories]
        return model.predict_proba(frame)

    explainer = LimeTabularExplainer(
        encoded.to_numpy(dtype=float), feature_names=FEATURES,
        categorical_features=categorical_indices, categorical_names=codes,
        class_names=[f"label_{value}" for value in model.classes_],
        mode="classification", discretize_continuous=True, random_state=seed,
    )
    positive_index = int(np.flatnonzero(np.asarray(model.classes_) == 1)[0])
    explanation = explainer.explain_instance(
        instance.to_numpy(dtype=float)[0], predict_decoded,
        labels=(positive_index,), num_features=min(10, len(FEATURES)), num_samples=samples,
    )
    out.mkdir(parents=True, exist_ok=True)
    explanation.save_to_file(str(out / "lime_explanation.html"))
    write_json(out / "lime_explanation.json", {
        "input_row": row, "seed": seed, "perturbation_samples": samples,
        "positive_label": 1,
        "model_probability_label_1": float(model.predict_proba(inputs.iloc[[row]])[0, positive_index]),
        "local_surrogate_r_squared": float(explanation.score),
        "contributions": [{"condition": condition, "weight": float(weight)} for condition, weight in explanation.as_list(label=positive_index)],
        "interpretation": "A local surrogate explanation, not a causal effect or a global feature ranking.",
        "missing_numeric_values": "Filled using the model's fitted training-only imputation values for LIME perturbations.",
    })

