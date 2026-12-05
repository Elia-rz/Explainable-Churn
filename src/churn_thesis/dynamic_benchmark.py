"""Evaluate the thesis method/pool matrix with shared fold-local components."""

from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold, train_test_split

from .data import FEATURES, USER_ID, load_training_data
from .dynamic_models import (
    METHODS, DCS_METHODS, FittedDynamicModel, create_pool, fit_pool,
    fit_selector, prepare_partition, selector_parameters,
)
from .workflow import evaluate, write_json


def read_dynamic_config(path):
    config = json.loads(Path(path).read_text())
    required = {"description", "seed", "model_seed", "test_fraction", "dsel_fraction", "cv_folds", "neighbor_k", "pools", "pool_definitions", "methods"}
    if set(config) != required:
        raise ValueError(f"Dynamic config must contain exactly {sorted(required)}")
    if not 0 < config["test_fraction"] < 1 or not 0 < config["dsel_fraction"] < 1:
        raise ValueError("Test and DSEL fractions must be between 0 and 1.")
    if not isinstance(config["cv_folds"], int) or config["cv_folds"] < 2:
        raise ValueError("At least two CV folds are required.")
    if not config["pools"] or len(set(config["pools"])) != len(config["pools"]):
        raise ValueError("Choose a nonempty list of unique pool names.")
    if not config["methods"]:
        raise ValueError("Choose at least one dynamic method.")
    for name in config["pools"]:
        pool = create_pool(name, config["pool_definitions"], config["model_seed"])
        if not isinstance(pool, list) and not hasattr(pool, "estimators_") and not hasattr(pool, "n_estimators"):
            raise ValueError("Each evaluated pool must be an ensemble or a heterogeneous list.")
    for name, grid in config["methods"].items():
        if name not in METHODS:
            raise ValueError(f"Unknown dynamic method: {name}")
        for parameters in ParameterGrid(grid):
            selector_parameters(name, parameters, config["neighbor_k"], config["model_seed"])
    return config


def candidates(config):
    result = []
    for pool in config["pools"]:
        for method, grid in config["methods"].items():
            for index, parameters in enumerate(ParameterGrid(grid)):
                result.append({"candidate": f"{pool}__{method}__{index}", "pool": pool,
                               "method": method, "family": "DCS" if method in DCS_METHODS else "DES",
                               "parameters": parameters})
    return result


def pool_scores(pool, X, y):
    """Static pool reference using the same fitted base estimators as selectors."""
    if isinstance(pool, list):
        probabilities = np.mean([model.predict_proba(X) for model in pool], axis=0)
        classes = pool[0].classes_
    else:
        probabilities = pool.predict_proba(X)
        classes = pool.classes_
    classes = np.asarray(classes)
    predicted = classes[np.argmax(probabilities, axis=1)]
    positive = probabilities[:, int(np.flatnonzero(classes == 1)[0])]
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "precision_label_1": float(precision_score(y, predicted, zero_division=0)),
        "recall_label_1": float(recall_score(y, predicted, zero_division=0)),
        "f1_label_1": float(f1_score(y, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, positive)),
        "average_precision": float(average_precision_score(y, positive)),
    }


def benchmark_dynamic(data_path, config_path, output_path):
    config = read_dynamic_config(config_path)
    matrix = candidates(config)
    out = Path(output_path)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose a new, empty dynamic benchmark output folder.")
    frame, X, y = load_training_data(data_path)
    dev, test = train_test_split(np.arange(len(X)), test_size=config["test_fraction"],
                                 random_state=config["seed"], stratify=y)
    cv = StratifiedKFold(n_splits=config["cv_folds"], shuffle=True, random_state=config["seed"])
    folds = list(cv.split(X.iloc[dev], y.iloc[dev]))
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "config.json", config)
    write_json(out / "experiment_matrix.json", matrix)
    split_rows = pd.DataFrame({"source_row": np.arange(len(frame)), USER_ID: frame[USER_ID], "split": "development"})
    split_rows.loc[test, "split"] = "test"
    split_rows.to_csv(out / "split_assignments.csv", index=False)
    fold_scores, errors, baseline_scores, split_audit = [], [], [], []
    started = time.perf_counter()
    print(f"Comparing {len(matrix)} configurations across {len(folds)} development CV folds.", flush=True)
    for fold, (training, validation) in enumerate(folds):
        # This partition and fitted preprocessing are identical for all pools.
        source_train = dev[training]
        source_validation = dev[validation]
        partition = prepare_partition(X.iloc[source_train], y.iloc[source_train], config["dsel_fraction"], config["seed"])
        for role, values in [("pool", source_train[partition.pool_positions]), ("dsel", source_train[partition.dsel_positions]), ("validation", source_validation)]:
            split_audit.extend({"fold": fold, "source_row": int(value), "role": role} for value in values)
        for pool_name in config["pools"]:
            pool_start = time.perf_counter()
            try:
                pool = fit_pool(create_pool(pool_name, config["pool_definitions"], config["model_seed"]), partition)
                baseline = pool_scores(pool, partition.preprocessor.transform(X.iloc[source_validation]), y.iloc[source_validation])
                baseline_scores.append({"phase": "cv", "fold": fold, "pool": pool_name, **baseline})
            except Exception as exc:
                errors.append({"phase": "cv_pool", "fold": fold, "pool": pool_name, "error": f"{type(exc).__name__}: {exc}"})
                print(f"CV pool failed: {pool_name}: {exc}", flush=True)
                continue
            for candidate in (row for row in matrix if row["pool"] == pool_name):
                try:
                    selector = fit_selector(candidate["method"], candidate["parameters"], pool, partition, config["neighbor_k"], config["model_seed"])
                    model = FittedDynamicModel(partition, pool, selector, candidate["method"], pool_name, FEATURES)
                    metrics, _, _ = evaluate(model, X.iloc[source_validation], y.iloc[source_validation])
                    fold_scores.append({"fold": fold, **candidate, **metrics})
                except Exception as exc:
                    errors.append({"phase": "cv_selector", "fold": fold, **candidate, "error": f"{type(exc).__name__}: {exc}"})
                    print(f"CV selector failed: {candidate['candidate']}: {exc}", flush=True)
            write_json(out / "cv_checkpoint.json", {"scores": fold_scores, "errors": errors})
            print(f"CV fold {fold+1}/{len(folds)}: {pool_name} complete ({time.perf_counter()-pool_start:.1f}s)", flush=True)

    pd.DataFrame(split_audit).to_csv(out / "cv_split_assignments.csv", index=False)
    pd.DataFrame(fold_scores).to_csv(out / "cv_fold_metrics.csv", index=False)
    rankings = []
    for candidate in matrix:
        scores = [row for row in fold_scores if row["candidate"] == candidate["candidate"]]
        complete = len(scores) == config["cv_folds"]
        entry = {**candidate, "cv_completed_folds": len(scores), "cv_status": "ok" if complete else "failed"}
        for key in ["accuracy", "precision_label_1", "recall_label_1", "f1_label_1", "roc_auc", "average_precision"]:
            entry[f"cv_mean_{key}"] = float(np.mean([r[key] for r in scores])) if complete else None
            entry[f"cv_std_{key}"] = float(np.std([r[key] for r in scores])) if complete else None
        rankings.append(entry)
    complete = [row for row in rankings if row["cv_status"] == "ok"]
    if not complete:
        write_json(out / "errors.json", errors)
        raise ValueError("No configuration completed CV. Review the errors file.")
    winner = max(complete, key=lambda row: row["cv_mean_f1_label_1"])
    write_json(out / "model_selection.json", {
        "selected_candidate": winner["candidate"], "selection_rule": "Highest mean development CV F1 for label 1, before final test evaluation",
        "winner": winner,
    })
    print(f"CV-selected configuration: {winner['candidate']}. Starting fixed-model test evaluation.", flush=True)

    partition = prepare_partition(X.iloc[dev], y.iloc[dev], config["dsel_fraction"], config["seed"])
    final_audit = []
    for role, values in [("pool", dev[partition.pool_positions]), ("dsel", dev[partition.dsel_positions]), ("test", test)]:
        final_audit.extend({"source_row": int(value), "role": role} for value in values)
    pd.DataFrame(final_audit).to_csv(out / "final_split_assignments.csv", index=False)
    results = []
    for pool_name in config["pools"]:
        pool_start = time.perf_counter()
        try:
            pool = fit_pool(create_pool(pool_name, config["pool_definitions"], config["model_seed"]), partition)
            baseline = pool_scores(pool, partition.preprocessor.transform(X.iloc[test]), y.iloc[test])
            baseline_scores.append({"phase": "test", "fold": -1, "pool": pool_name, **baseline})
        except Exception as exc:
            errors.append({"phase": "test_pool", "pool": pool_name, "error": f"{type(exc).__name__}: {exc}"})
            continue
        for candidate in (row for row in rankings if row["pool"] == pool_name):
            if candidate["cv_status"] != "ok":
                results.append({**candidate, "selected_by_cv": False, "test_status": "not_evaluated_cv_failure"})
                continue
            try:
                selector = fit_selector(candidate["method"], candidate["parameters"], pool, partition, config["neighbor_k"], config["model_seed"])
                model = FittedDynamicModel(partition, pool, selector, candidate["method"], pool_name, FEATURES)
                metrics, predicted, probabilities = evaluate(model, X.iloc[test], y.iloc[test])
                selected = candidate["candidate"] == winner["candidate"]
                results.append({**candidate, "selected_by_cv": selected, "test_status": "ok", **{f"test_{k}": v for k,v in metrics.items()}})
                if selected:
                    joblib.dump(model, out / "selected_dynamic_model.joblib", compress=3)
                    pd.DataFrame({"source_row": test, USER_ID: frame.iloc[test][USER_ID].to_numpy(), "true_label": y.iloc[test].to_numpy(), "predicted_label": predicted, "probability_label_1": probabilities}).to_csv(out / "selected_test_predictions.csv", index=False)
            except Exception as exc:
                errors.append({"phase": "test_selector", **candidate, "error": f"{type(exc).__name__}: {exc}"})
                results.append({**candidate, "selected_by_cv": candidate["candidate"] == winner["candidate"], "test_status": "failed"})
                print(f"Test selector failed: {candidate['candidate']}: {exc}", flush=True)
        write_json(out / "test_checkpoint.json", results)
        print(f"Final test: {pool_name} complete ({time.perf_counter()-pool_start:.1f}s)", flush=True)
    # Include visible status rows even for failed pool fits.
    accounted = {row["candidate"] for row in results}
    for candidate in rankings:
        if candidate["candidate"] not in accounted:
            results.append({**candidate, "selected_by_cv": candidate["candidate"] == winner["candidate"], "test_status": "pool_failed"})
    table = pd.DataFrame(results).sort_values("cv_mean_f1_label_1", ascending=False, na_position="last", kind="stable")
    table.to_csv(out / "dynamic_results.csv", index=False)
    pd.DataFrame(baseline_scores).to_csv(out / "static_pool_metrics.csv", index=False)
    write_json(out / "dynamic_results.json", results)
    write_json(out / "errors.json", errors)
    usable = table.loc[table.test_status == "ok"]
    if len(usable):
        best_per_method = usable.sort_values("cv_mean_f1_label_1", ascending=False, kind="stable").drop_duplicates(["pool", "method"])
        best_per_method.groupby(["pool", "family"])[["test_accuracy", "test_precision_label_1", "test_recall_label_1", "test_f1_label_1", "test_roc_auc"]].mean().to_csv(out / "family_means.csv")
        # These summaries are descriptive across methods, not confidence intervals.
        heatmap = best_per_method.pivot(index="method", columns="pool", values="test_f1_label_1")
        heatmap.to_csv(out / "test_f1_matrix.csv")
    write_json(out / "run_metadata.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.perf_counter()-started,
        "python_version": platform.python_version(),
        "package_versions": {name: version(name) for name in ["numpy", "pandas", "scikit-learn", "DESlib", "joblib"]},
        "data_sha256": sha256(Path(data_path).read_bytes()).hexdigest(),
        "total_rows": len(X), "development_rows": len(dev), "test_rows": len(test),
        "method_count": len(config["methods"]), "pool_count": len(config["pools"]),
        "configuration_count": len(matrix), "successful_cv_configurations": len(complete),
        "successful_test_configurations": len(usable), "error_count": len(errors),
        "pool_training_rows_final": len(partition.pool_y), "dsel_rows_final": len(partition.dsel_y),
        "selected_candidate": winner["candidate"],
        "limitations": ["Prepared DataShort1.csv is used; raw-feature reconstruction is not part of this run.",
                        "This holdout was already inspected in v1; treat this expanded analysis as exploratory.",
                        "This configuration is not an exact historical reproduction; see profile description and guide.",
                        "Outcome/observation timing in the supplied features remains unverified."],
    })
    X.iloc[dev].sample(n=min(500,len(dev)),random_state=config["seed"]).to_csv(out / "explanation_background.csv",index=False)
    frame.iloc[test[:5]].drop(columns=["Churn","Gender"],errors="ignore").to_csv(out / "example_input.csv",index=False)
    lines = ["# Full dynamic-selection comparison", "", config["description"], "",
             f"Methods: {len(config['methods'])}; pools: {len(config['pools'])}; configurations: {len(matrix)}.",
             f"Completed CV: {len(complete)}; completed test: {len(usable)}; errors: {len(errors)}.",
             f"Selected using development CV: **{winner['candidate']}**.", "",
             "| Pool | Method | CV F1 | Test F1 | Test accuracy |", "| --- | --- | ---: | ---: | ---: |"]
    for _, row in usable.head(12).iterrows():
        lines.append(f"| {row['pool']} | {row['method']} | {row['cv_mean_f1_label_1']:.4f} | {row['test_f1_label_1']:.4f} | {row['test_accuracy']:.4f} |")
    lines.extend(["", "Rows above are ordered by CV F1, not test performance. See dynamic_results.csv for every configuration.",
                  "The selected model is chosen before this run's test evaluation. The holdout was previously inspected in v1, so these expanded comparisons are exploratory.",
                  "The same pool and DSEL rows are used across methods. Each fold's preprocessing/pool is fitted once and then held fixed while selectors are fitted.",
                  "No pool/DSEL overlap is used in this profile. No equivalence with historical scores or future-period performance is claimed.", ""])
    (out / "RUN_SUMMARY.md").write_text("\n".join(lines),encoding="utf-8")
    if not (out / "selected_dynamic_model.joblib").exists():
        raise ValueError("The CV-selected model failed final fitting; review errors.json. No substitute was selected from test results.")
    print(f"Saved {len(results)} configuration rows to {out}",flush=True)
    return {"selected": winner["candidate"], "completed": len(usable), "errors": len(errors)}
