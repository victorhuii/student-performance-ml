# Predicting student academic performance

[Final project report](https://docs.google.com/document/d/1iXZnZ5Nt3B-JEPNc8j-V7WM7b3DOGT-y/edit#heading=h.omii8w7a1ueg)

UC Berkeley IEOR 142A, Introduction to Machine Learning and Data Analytics, Fall 2026. Group final project, due December 12, 2026.

The technical analysis is complete. The executed notebooks and the files in `results/` are the project record.

## Team

- Sanjana Premkumar
- Alfredo Mendiola Lozano
- Arya A Patel
- Victor Chun Sing Hui
- Ariana Ghimire

## Research question

How accurately can we predict students' final academic performance using information available about their backgrounds and learning behaviors?

This is a predictive project. It does not estimate the causal effect of any student characteristic.

The target is `G3`, the final Portuguese grade, on a 0–20 scale. The modeling table is the Portuguese course file, which has 649 students. All 649 rows are kept, including final grades of 0. The mathematics file is stored with the raw data and is not used for modeling. The two course files are not merged, because many students appear in both and the shared demographic fields are not a unique student ID.

## Experiments

The same students, the same train-test split, and the same five cross-validation folds are used in both experiments.

| Experiment | Predictors | What the prediction represents |
| --- | --- | --- |
| A | All columns except `G1`, `G2`, and `G3` | A prediction that does not use earlier grades in the course. Some of the remaining predictors can still be measured during the course, so this is not a beginning-of-semester model. |
| B | All columns except `G3`, including `G1` and `G2` | A prediction made with the first- and second-period grades available. |

Five models are compared in each experiment:

- Mean prediction baseline
- Linear regression
- Regression tree
- Random forest
- Gradient boosting

The split is an 80/20 shuffle (`random_state=42`), with five shuffled folds on the training rows (`random_state=42`). It is not stratified. That gives 519 training rows and 130 test rows. The metrics are MAE and RMSE, in final-grade points. Model selection uses the unweighted mean of the five fold validation RMSEs. Encoding is fit on the training rows inside each fold. Predictions are not clipped or rounded.

The preferred models were locked from those cross-validation scores before the test set was scored. The test ranking is reported beside them and does not replace the choice.

| Experiment | Preferred by cross-validation | Mean fold RMSE | Test RMSE | Best test RMSE |
| --- | --- | ---: | ---: | --- |
| A | Random forest | 2.646 | 2.778 | Random forest, 2.778 |
| B | Gradient boosting | 1.270 | 1.259 | Linear regression, 1.215 |

In Experiment A the cross-validation choice also has the lowest test RMSE. In Experiment B it does not. Gradient boosting remains the preferred Experiment B model. The three-decimal scores above come from `results/modeling/final_comparison_display.csv`. Full-precision scores are in `results/modeling/final_comparison.csv`.

## Data and license

The data are the Student Performance dataset from the UCI Machine Learning Repository. School reports and questionnaires from two Portuguese secondary schools describe student background, study behavior, and grades in Mathematics and Portuguese. UCI lists Paulo Cortez as the creator. The introductory paper is Cortez and Silva (2008).

Dataset citation, as given by UCI:

> Cortez, P. (2008). Student Performance [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T.

Introductory paper, as requested by the original UCI citation note:

> Cortez, P., & Silva, A. (2008). Using data mining to predict secondary school student performance. In A. Brito & J. Teixeira (Eds.), *Proceedings of 5th Future Business Technology Conference (FUBUTEC 2008)* (pp. 5–12). Porto, Portugal: EUROSIS. ISBN 978-9077381-39-7.

UCI states that this dataset is licensed under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/legalcode) license. Reuse requires attribution. The raw files in `data/raw/` are the files distributed with the dataset, including `student.txt` and `student-merge.R`.

## Repository layout

```text
data/raw/                  original UCI files
data/processed/            validated Portuguese table
data/DATA_DICTIONARY.md    column definitions, coding, and timing
notebooks/                 executed analysis, notebooks 01 through 12
src/preprocessing.py       shared loading, splits, and encoder
results/splits/            frozen train, test, and cross-validation indices
results/modeling/          cross-validation scores, predictions, and the final comparison
figures/eda/               training-set figures
figures/modeling/          model, importance, and subgroup figures
MODELING_GUIDE.md          shared split and preprocessing rules
requirements.txt           package versions used to run the notebooks
```

`MODELING_GUIDE.md` describes how the shared split and preprocessor are used. The fitted models and their saved scores are already in the notebooks and `results/modeling/`.

## Main results

On the selection metric, every model improves on the mean baseline. In Experiment A the baseline mean fold RMSE is 3.233 and the preferred random forest is 2.646. In Experiment B the same baseline is 3.233 and the preferred gradient booster is 1.270. Most of that further reduction appears when `G1` and `G2` are available. The comparison between the Experiment A forest and the Experiment B booster also changes the algorithm.

Permutation importance for the Experiment A forest is led by past failures, school, plans for higher education, and extra school support. For the Experiment B booster it is led by `G2`, then `G1`, then absences. Subgroup tables are exploratory because they use the same folds that selected the hyperparameters. The saved files are `results/modeling/feature_importance_permutation_summary.csv` and `results/modeling/subgroup_oof_metrics.csv`.

## Setup

The notebooks were executed with Python 3.14.7. The recorded package versions are scikit-learn 1.9.1, NumPy 2.5.5, pandas 3.1.2, and joblib 1.6.0, in `results/modeling/final_environment.csv`. The packages pinned for that run are in `requirements.txt`.

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name student-performance --display-name "student-performance"
```

Select this environment before opening a notebook. Notebooks 01–04 store a Python 3 kernel name, and notebooks 05–10 store `student-performance`. Either name works when it points at this environment.

The executed notebooks, in order, are:

1. `notebooks/01_data_cleaning.ipynb` checks the raw file, writes `data/processed/student_por_clean.csv`, and writes the split files.
2. `notebooks/02_exploratory_data_analysis.ipynb` describes the 519 training students.
3. `notebooks/03_mean_baseline.ipynb` fits the fold-specific mean baseline.
4. `notebooks/04_linear_regression.ipynb` fits linear regression with a reference level for each categorical variable.
5. `notebooks/05_regression_tree.ipynb` selects a regression tree on the saved folds.
6. `notebooks/06_random_forest.ipynb` selects a random forest on the saved folds.
7. `notebooks/07_gradient_boosting.ipynb` selects a gradient boosting model on the saved folds.
8. `notebooks/08_final_evaluation.ipynb` locks the preferred models and scores the 130 test rows once.
9. `notebooks/09_feature_importance.ipynb` computes impurity and permutation importance from the locked settings.
10. `notebooks/10_subgroup_analysis.ipynb` summarizes the saved predictions by subgroup.
11. `notebooks/11_extended_analysis.ipynb` adds Lasso, at-risk flagging, logistic regression, zero-grade checks, and bootstrap intervals.
12. `notebooks/12_validation.ipynb` reproduces the extended results and examines flagging thresholds using training out-of-fold predictions.

To run notebooks 11 and 12, install `requirements-extended.txt`, select that Python environment in Jupyter or VS Code, and run each notebook from top to bottom. Their outputs are saved in `results/extended/` and `results/validation/`, respectively. For command-line runs, use `python scripts/run_notebooks.py --original` in the first environment, then run `python scripts/run_notebooks.py` and `python scripts/run_notebooks.py --validation` in the second.

The saved outputs are the results used for the report. The files in `results/splits/` remain the project split. The preferred models remain the cross-validation choices in `results/modeling/final_preferred_models.csv`. The test predictions in `results/modeling/final_test_predictions.csv` are the test scores for this project.
