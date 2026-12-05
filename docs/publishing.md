# Put this folder on GitHub

Suggested repository name: **explainable-churn**.

Suggested description:

> Dynamic model selection for customer churn: 16 methods, seven classifier pools, reproducible evaluation, and a synthetic Python demo.

Suggested topics: `customer-churn`, `machine-learning`, `dynamic-ensemble-selection`, `explainable-ai`, `scikit-learn`, `reproducible-research`, `python`.

This prepared folder has not been uploaded to GitHub. Keep your complete thesis archive separately. Review the existing publication/licensing issue described in [NOTICE.md](../NOTICE.md) before public release; no open-source license has been assigned in this draft.

When creating the repository, use this folder's existing README and configuration files. The repository root should contain `README.md`, `pyproject.toml`, `src/`, `docs/`, and the other project folders, rather than an extra enclosing folder above them.

Preserve the `docs/assets/` directory so the cover, workflow, and result image display. Include `.gitignore` and `.github/workflows/tests.yml`; these filenames may be hidden in Finder. GitHub will render the README automatically. The workflow will establish its own CI status after upload.

The included `.gitignore` excludes local environments, private input locations, and generated model/output files from normal Git use. Continue to keep private datasets outside this public project folder when using browser uploads, which do not apply Git's ignore rules in the same way.
