![Explainable Churn — abstract cover artwork showing branching model paths](docs/assets/cover.png)

# Explainable Churn

### Choosing the right classifiers for each customer.

**A research workflow for customer churn prediction, dynamic model selection, and local explanations.**

Built from **Elia Rezaeian’s master’s-thesis research** at Amirkabir University of Technology. The repository brings the modeling experiments into a configurable Python project with a public synthetic demo.

| **16 dynamic methods** | **7 classifier pools** | **112 compared configurations** |
|:---:|:---:|:---:|
| Classifier and ensemble selection | Homogeneous and mixed pools | Consistent development CV and holdout evaluation |

**[Run the demo](#quick-start)** · **[Explore the results](#research-results)** · **[See the methods](#the-experiment-matrix)** · **[Read the protocol](docs/methodology.md)**

## The research question

**Could different classifiers be better suited to different customers?**

A customer who gradually becomes inactive may look different from one who encounters repeated failed transactions. Dynamic selection estimates which classifiers are competent around a particular query and uses those estimates to choose a classifier or ensemble.

This project investigates that idea for churn prediction using prepared behavioral and RFM features—**recency, frequency, monetary value**, and related transaction measures. It also uses LIME to examine individual predictions.

My work spans the research question, transaction-based feature design, comparative modeling, and interpretation. The current repository focuses on the **prepared-feature modeling stage** and makes the evaluation reusable. The selection algorithms themselves come from **DESlib**.

## What you can explore

- **Compare every method–pool combination.** Define the matrix in JSON and collect results in one table.
- **Inspect the evaluation boundaries.** Preprocessing is fitted within training; classifier-pool, selection, validation, and test rows have explicit roles.
- **Choose models using development CV.** Test scores describe fixed configurations after the choice is made.
- **Explain one prediction.** Reload a fitted model and generate a local LIME explanation.
- **Run without research-data access.** The bundled 600-record demo is fully synthetic and reproducible from code.

![Evaluation workflow showing separate development, pool-training, dynamic-selection, validation, and holdout roles](docs/assets/workflow.png)

## Quick start

Use **Python 3.10–3.12**. Local verification used Python 3.12 on Linux; the commands below also describe the macOS setup.

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

Run the small public demo—three selectors across two pools:

```bash
python -m churn_thesis benchmark-dynamic \
  --data data/demo/synthetic_customers.csv \
  --config configs/demo_dynamic.json \
  --output outputs/demo
```

Open `outputs/demo/RUN_SUMMARY.md` for the selected configuration and `outputs/demo/dynamic_results.csv` for all six combinations. The command also saves the fitted model, split assignments, pool references, and execution metadata.

**No private data are required for these commands.** Demo metrics describe generated records; they are separate from the research results below. Choose a fresh output folder for each run.

<details>
<summary><strong>Run all 112 combinations, or compare static baselines</strong></summary>

Run the full compact matrix on the synthetic data:

```bash
python -m churn_thesis benchmark-dynamic \
  --data data/demo/synthetic_customers.csv \
  --config configs/dynamic_full.json \
  --output outputs/full-demo
```

Compare a majority-class reference, logistic regression, and KNOP:

```bash
python -m churn_thesis train \
  --data data/demo/synthetic_customers.csv \
  --config configs/demo.json \
  --output outputs/baselines
```

Regenerate the fictional records:

```bash
python scripts/make_demo_data.py --rows 600 --seed 42
```

</details>

## The experiment matrix

| Family | Methods |
| --- | --- |
| **Dynamic classifier selection — DCS** | OLA, MCB, APriori, APosteriori, LCA, MLA, Rank |
| **Dynamic ensemble selection — DES** | KNORA-U, KNORA-E, DES-P, KNOP, DESClustering, DESKNN, DESMI, DESKL, META-DES |

**Pools:** default bagged trees, configured bagged trees, random forest, bagged SVM, bagged KNN, bagged logistic regression, and a heterogeneous pool.

The heterogeneous pool follows the appendix’s structure: a random forest, bagged KNN, ordinary KNN, bagged logistic regression, and bagged SVM act as its five members. **KNN, KNOP, KNORA-U/E, and DES-KNN are distinct methods.**

To search several KNOP neighborhood sizes, edit a copy of the configuration:

```json
"KNOP": {"k": [7, 15, 30]}
```

The runner expands the grid and includes each setting in development CV. It fits each pool once per fold and reuses it across selectors. **[See the configuration guide →](docs/experiments.md)**

## Research results

Two result sets are retained with their original context:

| Experiment | Model | Test accuracy | Test F1 |
| --- | --- | ---: | ---: |
| **Original thesis, final test comparison** | KNOP + bagged decision trees | **84.78%** | **80.45%** |
| **Compact refactored comparison, selected by CV** | DESClustering + random-forest pool | **84.17%** | **79.03%** |

**These experiments use different model settings and evaluation details.** The compact comparison is an exploratory rerun on 4,926 prepared private customer records. Its holdout had already been inspected during an earlier refactoring stage. It does not establish an improvement over the thesis or prospective forecasting performance.

![Heatmap of test F1 across all 16 methods and seven pools in the compact private-data rerun; red outline marks the CV-selected configuration](docs/assets/research-heatmap.png)

*Reference figure: compact private-data rerun. The outline marks the CV choice, which can differ from the highest test score. Synthetic demo runs produce different values.*

**Explore the evidence:** [all 112 configurations](reports/reference/dynamic_results.csv) · [static pool references](reports/reference/static_pool_metrics.csv) · [DCS/DES family means](reports/reference/family_means.csv) · [protocol and limitations](docs/methodology.md).

Only aggregate research metrics are included. The private inputs, row-level predictions, selection-set records, and fitted research artifacts are excluded. The synthetic demo reproduces the software workflow; it cannot reproduce the private-data numbers.

## Explain an individual prediction

After the quick demo, generate an explanation for its first held-out example:

```bash
python -m churn_thesis explain \
  --model outputs/demo/selected_dynamic_model.joblib \
  --input outputs/demo/example_input.csv \
  --background outputs/demo/explanation_background.csv \
  --row 0 \
  --samples 2000 \
  --output outputs/explanation
```

Open the resulting `lime_explanation.html` for the interactive explanation. The background comes from development-training rows. The model’s fitted preprocessing is preserved when predicting and explaining.

<details>
<summary><strong>Check explanation quality, not just the picture</strong></summary>

LIME fits a local surrogate. Its weights describe that approximation, not causal effects. Always inspect `local_surrogate_r_squared` in the generated JSON. For the first held-out fictional customer in this demo, the dynamic model's surrogate fit is low (about 0.04). Its output demonstrates the interface, but should not be treated as a faithful explanation of that prediction.

</details>

To make predictions without retraining:

```bash
python -m churn_thesis predict \
  --model outputs/demo/selected_dynamic_model.joblib \
  --input outputs/demo/example_input.csv \
  --output outputs/predictions.csv
```

## Repository map

| Location | Purpose |
| --- | --- |
| `src/churn_thesis/data.py` | Input validation and fitted preprocessing |
| `src/churn_thesis/models.py` | Static baselines and the original cleaned KNOP wrapper |
| `src/churn_thesis/dynamic_models.py` | Dynamic-method registry and classifier-pool construction |
| `src/churn_thesis/dynamic_benchmark.py` | CV, matrix comparison, selection, and evaluation |
| `src/churn_thesis/explain.py` | Local LIME explanations |
| `configs/` | Demo, full-matrix, and historical-pool profiles |
| `data/demo/` | Fictional records and generator provenance |
| `reports/reference/` | Aggregate metrics from the private research rerun |
| `tests/` | Behavior and integration checks |

## Reproducibility and scope

**Implemented:** prepared-feature validation; training-only preprocessing; static baselines; all 16 dynamic selectors; configurable pools and grids; CV-based selection; exported metrics and split roles; prediction; local explanations.

**Still to reconstruct:** the complete original transaction-to-feature pipeline, demographic joins, and exact churn-label timing. The current workflow begins with prepared customer features. The original XGBoost/LightGBM searches and sampling ablations are outside this release.

Dependencies are pinned for DESlib compatibility. The tests cover all selector APIs, data separation, preprocessing, configuration grids, and the synthetic demo. Saved-model prediction and explanation commands were also checked locally. A GitHub Actions workflow is included; its remote status is established after the repository is uploaded.

**[Data schema](docs/data_schema.md)** · **[Methodology](docs/methodology.md)** · **[Local verification](docs/validation.md)**

## Author and foundations

**Elia Rezaeian** — master’s-thesis research at **Amirkabir University of Technology**; repository refactored for reproducible experimentation.

Built with [scikit-learn](https://scikit-learn.org/), [DESlib](https://github.com/scikit-learn-contrib/DESlib), and [LIME](https://github.com/marcotcr/lime). These libraries provide the underlying algorithms; this project contributes the research application and experiment workflow. Software citation metadata is available in [`CITATION.cff`](CITATION.cff).

See [`NOTICE.md`](NOTICE.md) for attribution and draft publication/licensing status.
