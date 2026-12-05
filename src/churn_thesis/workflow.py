"""Reproducible model selection and a final held-out evaluation."""

from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, ConfusionMatrixDisplay, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from .data import FEATURES, TARGET, USER_ID, load_training_data, validate_features
from .models import build_model


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"seed", "test_fraction", "cv_folds", "n_jobs", "selection_metric", "candidates"}
    if set(config) != required:
        raise ValueError(f"Config must contain exactly: {sorted(required)}")
    if not 0 < config["test_fraction"] < 1:
        raise ValueError("test_fraction must be between 0 and 1.")
    if not isinstance(config["cv_folds"], int) or config["cv_folds"] < 2:
        raise ValueError("cv_folds must be an integer of at least 2.")
    if config["selection_metric"] != "f1":
        raise ValueError("This release selects by F1 for label 1.")
    if not isinstance(config["candidates"], dict) or not config["candidates"]:
        raise ValueError("At least one candidate model is required.")
    for name, grid in config["candidates"].items():
        build_model(name, config["seed"])
        if not isinstance(grid, dict) or any(not isinstance(v, list) or not v for v in grid.values()):
            raise ValueError(f"Each parameter grid for {name} must map names to nonempty lists.")
    return config


def positive_probability(model, X):
    position = np.flatnonzero(np.asarray(model.classes_) == 1)
    if len(position) != 1:
        raise ValueError("Fitted model does not contain positive class 1.")
    return model.predict_proba(X)[:, int(position[0])]


def evaluate(model, X, y):
    pred = model.predict(X)
    prob = positive_probability(model, X)
    metrics = {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision_label_1": float(precision_score(y, pred, zero_division=0)),
        "recall_label_1": float(recall_score(y, pred, zero_division=0)),
        "f1_label_1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "average_precision": float(average_precision_score(y, prob)),
    }
    return metrics, pred, prob


def train(data_path, config_path, output_path):
    config = read_config(config_path)
    output = Path(output_path)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output folder is not empty. Choose a new run folder to preserve previous results.")
    frame, X, y = load_training_data(data_path)
    development, test = train_test_split(
        np.arange(len(frame)), test_size=config["test_fraction"],
        random_state=config["seed"], stratify=y,
    )
    train_X, train_y = X.iloc[development], y.iloc[development]
    if train_y.value_counts().min() < config["cv_folds"]:
        raise ValueError("Too few development examples in a class for the configured CV folds.")
    cv = StratifiedKFold(n_splits=config["cv_folds"], shuffle=True, random_state=config["seed"])
    searches = {}
    selection = []
    for name, grid in config["candidates"].items():
        print(f"Training/tuning {name} using development data only...", flush=True)
        search = GridSearchCV(
            build_model(name, config["seed"]), param_grid=grid,
            scoring="f1", cv=cv, n_jobs=config["n_jobs"],
            refit=True, error_score="raise", return_train_score=False,
        ).fit(train_X, train_y)
        searches[name] = search
        selection.append({
            "model": name, "cv_mean_f1": float(search.best_score_),
            "cv_std_f1": float(search.cv_results_["std_test_score"][search.best_index_]),
            "best_parameters": search.best_params_,
        })

    # Choose the winner before reading the test labels for evaluation.
    selected = max(selection, key=lambda row: row["cv_mean_f1"])["model"]
    print(f"Selected by development CV: {selected}. Evaluating fixed models on the test split...", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / "models").mkdir()
    (output / "figures").mkdir()
    write_json(output / "config.json", config)
    write_json(output / "model_selection.json", {"selected_model": selected, "candidates": selection})
    splits = pd.DataFrame({"source_row": np.arange(len(frame)), USER_ID: frame[USER_ID], "split": "development"})
    splits.loc[test, "split"] = "test"
    splits.to_csv(output / "split_assignments.csv", index=False)

    roc_fig, roc_ax = plt.subplots(figsize=(7, 5))
    pr_fig, pr_ax = plt.subplots(figsize=(7, 5))
    results = []
    selected_predictions = None
    for row in selection:
        name = row["model"]
        model = searches[name].best_estimator_
        metrics, pred, prob = evaluate(model, X.iloc[test], y.iloc[test])
        results.append({"model": name, "selected_by_cv": name == selected,
                        "cv_mean_f1": row["cv_mean_f1"], **metrics})
        joblib.dump(model, output / "models" / f"{name}.joblib", compress=3)
        details = searches[name].cv_results_
        write_json(output / f"cv_{name}.json", [
            {"parameters": p, "mean_validation_f1": float(mean), "std_validation_f1": float(std)}
            for p, mean, std in zip(details["params"], details["mean_test_score"], details["std_test_score"])
        ])
        fpr, tpr, _ = roc_curve(y.iloc[test], prob)
        roc_ax.plot(fpr, tpr, label=f"{name} (AUC {metrics['roc_auc']:.3f})")
        precision, recall, _ = precision_recall_curve(y.iloc[test], prob)
        pr_ax.plot(recall, precision, label=f"{name} (AP {metrics['average_precision']:.3f})")
        if name == selected:
            selected_predictions = pred
            joblib.dump(model, output / "selected_model.joblib", compress=3)
            pd.DataFrame({
                "source_row": test, USER_ID: frame.iloc[test][USER_ID].to_numpy(),
                "true_label": y.iloc[test].to_numpy(), "predicted_label": pred,
                "probability_label_1": prob,
            }).to_csv(output / "test_predictions.csv", index=False)
    pd.DataFrame(results).sort_values("cv_mean_f1", ascending=False).to_csv(output / "metrics.csv", index=False)
    write_json(output / "metrics.json", results)
    roc_ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    roc_ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Fixed-model test ROC curves")
    roc_ax.legend(fontsize=8)
    roc_fig.tight_layout()
    roc_fig.savefig(output / "figures" / "roc_curves.png", dpi=160)
    plt.close(roc_fig)
    pr_ax.axhline(float(y.iloc[test].mean()), color="black", linestyle="--", linewidth=1)
    pr_ax.set(xlabel="Recall (label 1)", ylabel="Precision (label 1)", title="Fixed-model test precision–recall curves")
    pr_ax.legend(fontsize=8)
    pr_fig.tight_layout()
    pr_fig.savefig(output / "figures" / "precision_recall_curves.png", dpi=160)
    plt.close(pr_fig)
    cm_fig, cm_ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(confusion_matrix(y.iloc[test], selected_predictions, labels=[0, 1]), display_labels=[0, 1]).plot(ax=cm_ax, colorbar=False)
    cm_ax.set_title(f"Selected model: {selected}")
    cm_fig.tight_layout()
    cm_fig.savefig(output / "figures" / "selected_confusion_matrix.png", dpi=160)
    plt.close(cm_fig)

    # Training-only reference rows for local explanation; no test rows enter it.
    background = train_X.sample(n=min(500, len(train_X)), random_state=config["seed"])
    background.to_csv(output / "explanation_background.csv", index=False)
    versions = {name: version(name) for name in ["numpy", "scipy", "pandas", "scikit-learn", "matplotlib", "joblib", "DESlib", "lime"]}
    write_json(output / "run_metadata.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(), "package_versions": versions,
        "data_sha256": sha256(Path(data_path).read_bytes()).hexdigest(),
        "source_filename": Path(data_path).name,
        "rows": len(frame), "development_rows": len(development), "test_rows": len(test),
        "features": FEATURES, "excluded": [USER_ID, "Gender", TARGET],
        "target": TARGET, "positive_label": 1,
        "positive_label_evidence": "Thesis section 4-2-5 says class 1 represents customers who left the application.",
        "selected_model": selected, "selection_rule": "Highest mean development cross-validation F1, before test evaluation",
        "evaluation": "Stratified random user holdout; not a prospective temporal validation",
        "limitations": [
            "The label construction dates and feature observation windows remain unverified.",
            "Upstream temporal leakage in supplied aggregated features has not been ruled out.",
            "This is a modernized rerun, not an exact reproduction of historical thesis scores.",
            "Hyperparameter search is deliberately compact, not an exhaustive optimization.",
        ],
    })
    summary = ["# Cleaned modeling run", "", f"Selected by development CV: **{selected}**.", "",
               f"Data: {len(frame)} users; {len(development)} development and {len(test)} test rows.",
               f"Model selection: {config['cv_folds']}-fold stratified CV, F1 for label 1.", "",
               "| Model | CV F1 | Test F1 | Test accuracy | Test ROC AUC |", "| --- | ---: | ---: | ---: | ---: |"]
    for row in sorted(results, key=lambda r: r["cv_mean_f1"], reverse=True):
        summary.append(f"| {row['model']} | {row['cv_mean_f1']:.4f} | {row['f1_label_1']:.4f} | {row['accuracy']:.4f} | {row['roc_auc']:.4f} |")
    summary.extend(["", "Selection used CV results only. Test metrics describe this run and were not used to select its winner.",
                    "This random split does not establish future-period prediction performance. Feature/label timing still needs confirmation.",
                    "No equivalence with the original thesis evaluation is claimed.", ""])
    (output / "RUN_SUMMARY.md").write_text("\n".join(summary), encoding="utf-8")
    print(f"Saved run to {output}", flush=True)
    return {"selected_model": selected, "results": results}


def predict(model_path, input_path, output_path):
    # Only load artifacts you created or otherwise trust: joblib uses pickle.
    frame = pd.read_csv(input_path)
    X = validate_features(frame)
    model = joblib.load(model_path)
    result = pd.DataFrame({"predicted_label": model.predict(X), "probability_label_1": positive_probability(model, X)})
    if USER_ID in frame:
        result.insert(0, USER_ID, frame[USER_ID].to_numpy())
    out = Path(output_path)
    if out.exists():
        raise ValueError("Prediction output already exists; choose a new filename.")
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
