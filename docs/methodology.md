# Evaluation protocol and interpretation

## Research setting

The original thesis studied customer churn for a payment application using demographic and transaction-derived features. The final thesis test comparison reported KNOP with bagged decision trees at 84.777% accuracy and 80.452% F1 (Table 4-18).

The compact refactored comparison starts with a supplied prepared table of 4,926 users, not the original full transaction population. It compares 16 methods across seven pools. Its 1,478-row holdout was already inspected during an earlier refactoring stage, so the expanded analysis is exploratory.

## Data roles

The prepared table is split into 70% development and 30% fixed test rows, stratified by the binary target. Unique, nonmissing user IDs are required so the same user cannot appear on both sides of this split. User ID, Gender, and Churn are excluded from predictors, matching the original modeling source. Excluding Gender is not evidence of fairness.

Each development CV training fold is split again into classifier-pool training and DSEL, the dynamic-selection dataset. Preprocessing is fitted on pool-training rows only. It is then applied to DSEL and validation rows. The base classifiers learn on pool-training rows; selectors estimate competence using DSEL. All methods share the same row roles and fitted pool within a fold.

After CV selects the configuration, it is refitted on the development set using the same pool/DSEL separation. Fixed configurations are evaluated on test data. Static-pool references use the same base estimators and do not acquire additional DSEL training rows.

## Preprocessing and metrics

Numeric columns use median imputation and standard scaling. Categorical columns use most-frequent imputation and one-hot encoding, with unknown categories ignored during transformation. All fitted state is learned in the relevant training subset.

Model selection uses mean CV F1 for label 1. The thesis identifies class 1 as customers who left the application. Accuracy, balanced accuracy, precision, recall, F1, ROC AUC, and average precision are also recorded. Probability outputs are not claimed to be calibrated. Family averages are descriptive summaries across methods, not confidence intervals or hypothesis tests.

## Reading the reference results

`reports/reference/` contains aggregate results from the compact private-data rerun. DESClustering with a random-forest pool was selected using development CV: mean CV F1 0.777435, test accuracy 0.841678, and test F1 0.790323. A method with a higher test score does not retroactively become the selected winner.

Synthetic demo runs use generated fictional records and have different results. They verify the workflow, not the private study's performance. The private research table and its fitted model artifacts are not included; the exact reference scores cannot be independently regenerated from this distribution.

## Limits still to resolve

- Exact feature observation cutoffs and churn outcome windows have not been reconstructed. Timing leakage already embedded in the prepared table cannot be ruled out by cleaning the modeling stage.
- The random user holdout does not establish performance in a future period or another customer population.
- The complete original transaction cleaning, feature construction, demographic merge and label creation are not implemented here.
- Encoding, pool sizes, seeds, tuning budgets, and DSEL design differ from historical experiments. Score differences do not isolate the effect of any single correction.
- The compact matrix is a coverage benchmark, not exhaustive optimization of each algorithm.

DESlib permits training/DSEL overlap in some settings. This repository deliberately uses disjoint roles; it does not claim that every historical overlapping design was invalid. See the [DESlib tutorial](https://github.com/scikit-learn-contrib/DESlib/blob/master/docs/user_guide/tutorial.rst).
