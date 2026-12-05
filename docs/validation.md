# Local verification

Verified on December 5, 2026, using Python 3.12.16 on Linux and the pinned package versions. The code was installed in editable mode. The GitHub Actions workflow is provided but has not yet executed remotely.

## Checks completed

- **12 automated tests passed.** Coverage includes all 16 selector APIs, disjoint data roles, training-only preprocessing, schema/ID checks, configuration-grid selection, and synthetic-data consistency.
- **Quick public demo:** all six method/pool combinations completed CV and test evaluation.
- **Full public demo:** all 112 combinations completed three CV folds and test evaluation, with zero recorded errors.
- **Baseline command:** completed on the synthetic data with the provided configuration.
- **Saved-model inference:** the prediction CLI completed on the demo's held-out examples.
- **LIME command:** generated HTML and JSON using the training-only synthetic background. The first selected dynamic example has low local surrogate fit (R² about 0.04); successful execution does not validate the explanation's fidelity.
- **Repository contents:** private customer/transaction inputs, research model artifacts, row-level research outputs, and original thesis documents were excluded from the distribution.
- **README assets and links:** relative paths are checked against the repository; images are bundled locally.

The actual research matrix in `reports/reference/` was previously executed on the private prepared table. The synthetic demo is a separate software check and does not reproduce its numerical scores.

No validation on the user's Mac or a future-period customer dataset is claimed. Exact upstream feature/label timing remains outside the current implementation.
