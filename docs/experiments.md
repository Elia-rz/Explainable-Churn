# Configure and run experiments

All commands run from the repository root, after `python -m pip install -e .`.

| Profile | Purpose |
| --- | --- |
| `configs/demo_dynamic.json` | Six quick combinations: OLA, KNOP and META-DES across two pools |
| `configs/dynamic_full.json` | All 16 dynamic methods across seven pools: 112 configurations |
| `configs/dynamic_historical_pools.json` | Larger pool parameters recovered from the real-data appendix, with five evaluated pools |
| `configs/demo.json` | Small static/KNOP baseline comparison |
| `configs/default.json` | The earlier five-model baseline/tuning configuration |

## Experiment configuration

- `pools` lists evaluated pool names.
- `pool_definitions` describes estimator types and sklearn parameters. Heterogeneous pools reference member definitions.
- `methods` maps canonical method names to parameter grids. An empty object means one default setting.
- `neighbor_k` provides a common neighborhood size where supported; method grids can override it. DESClustering does not take `k`.
- `seed` controls data splitting; `model_seed` controls estimator randomness.
- `test_fraction`, `dsel_fraction`, and `cv_folds` define the evaluation protocol.

Pool, random-state, job-count and internal DESlib DSEL settings cannot be overridden in an individual method grid. The runner validates supported method parameters and exports explicit failure statuses rather than silently omitting configurations.

## Example: a KNOP grid

```json
"methods": {
  "OLA": {},
  "KNOP": {"k": [7, 15, 30]}
}
```

For two pools this runs eight configurations: one OLA and three KNOP settings per pool. Each setting enters CV. The global winner is chosen using mean development CV F1. Ties retain configuration order. Summary matrix cells use the CV-selected setting for each method/pool pair, not its highest test score.

## Output files

| File | What it records |
| --- | --- |
| `RUN_SUMMARY.md` | Counts, selected configuration, and leading CV-ranked rows |
| `dynamic_results.csv` | Every configuration, CV/test metrics, and status |
| `cv_fold_metrics.csv` | Fold-level metrics |
| `static_pool_metrics.csv` | Static references using the same trained pools |
| `family_means.csv` | Descriptive DCS/DES averages by pool |
| `test_f1_matrix.csv` | Method-by-pool test F1 after within-pair CV selection |
| `model_selection.json` | CV winner and selection rule |
| `selected_dynamic_model.joblib` | Fitted preprocessing and the selected dynamic estimator |
| `errors.json` | Errors with their method, pool, and phase |

The run also exports row-role assignments and example inputs locally. They remain under the git-ignored `outputs/` directory. Fitted joblib objects can contain selection-set representations, so they are excluded from this repository's distributed research artifacts.

## Historical pool profile

The larger profile records the real-data appendix's pool settings, including 100 bagged decision trees and a 300-tree random forest. Modern parameter names, probability-enabled SVMs, increased logistic iteration limits, one-hot encoding, disjoint DSEL, and the current CV protocol are intentional departures. This configuration does not claim exact historical reproduction and has not been executed for the published reference table.

To use another permitted prepared dataset, pass its path using `--data` and follow the schema in [data_schema.md](data_schema.md). The original private research dataset is not supplied or downloaded by the code.
