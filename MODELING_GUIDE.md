# Modeling guide

Use this guide when you train one of the planned models. The setup notebooks do not train them. The planned comparison is a mean baseline, linear regression, a regression tree, a random forest, and gradient boosting, for Experiment A and Experiment B.

Read `data/DATA_DICTIONARY.md` before choosing features. Experiment A drops `G1` and `G2` only. It is not a beginning-of-semester model: absences, study time, support, and the survey items may have been measured during the course. The UCI documentation does not give the questionnaire date.

## Setup

Run the commands below from the repository root, with the project environment activated.

```python
import sys
from pathlib import Path

sys.path.insert(0, "src")
import preprocessing as prep

data = prep.load_clean_data()
splits = prep.load_splits()
```

`splits["train_idx"]` and `splits["test_idx"]` are row positions in `data`. `splits["cv_folds"]` is a list of five dictionaries, each with `train_idx` and `val_idx`. Those validation rows are a subset of the training rows. The test rows do not appear in any fold.

The files behind these objects are:

- `results/splits/train_idx.csv`
- `results/splits/test_idx.csv`
- `results/splits/cv_folds.csv`, with columns `fold`, `role`, and `row_index`

Do not call `train_test_split` again, and do not edit those files. Both experiments must use them as they are. The split is an 80/20 shuffle with `random_state=42`, and the folds are `KFold(n_splits=5, shuffle=True, random_state=42)` on the training rows. The split is not stratified on `G3`.

## Train inside cross-validation

Build a new preprocessor for every fold and fit it only on that fold's training rows. Fitting one encoder on all training rows, and then scoring the validation folds, would let validation categories influence the encoding.

```python
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

experiment = "A"  # or "B"

fold_scores = []
for fold_id, fold in enumerate(splits["cv_folds"]):
    X_train, y_train = prep.get_xy(data, experiment, fold["train_idx"])
    X_val, y_val = prep.get_xy(data, experiment, fold["val_idx"])

    pipeline = Pipeline([
        ("preprocessor", prep.build_preprocessor(experiment)),
        ("model", LinearRegression()),
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_val)
    scores = prep.regression_metrics(y_val, predictions)
    scores["fold"] = fold_id
    fold_scores.append(scores)
```

Replace `LinearRegression()` with the model you were assigned. Keep the preprocessor step. For the mean baseline, predict the training-fold mean of `y_train` for every validation row and pass those predictions to `prep.regression_metrics`. Fit that mean on the fold's training rows only.

Pass the DataFrames from `get_xy` straight into the pipeline. The preprocessor selects columns by name, so those frames should keep the original column names.

`prep.regression_metrics` returns MAE and RMSE in final-grade points. Report both. A readable table uses three decimal places. Use the same function for every model so the comparison is on one scale.

`G3` is an integer from 0 to 20. The regression models may predict values between integers, below 0, or above 20. Leave those predictions unchanged when you calculate MAE and RMSE unless the group decides on a rounding rule and applies it to every model.

## Use the test set once

After the group has finished comparing models with cross-validation, fit the chosen pipeline on all `splits["train_idx"]` rows and evaluate it once on `splits["test_idx"]`. Do not use the test scores to choose a model or tune settings, and then report those same scores as the final result.

```python
X_train, y_train = prep.get_xy(data, experiment, splits["train_idx"])
X_test, y_test = prep.get_xy(data, experiment, splits["test_idx"])

final_pipeline = Pipeline([
    ("preprocessor", prep.build_preprocessor(experiment)),
    ("model", LinearRegression()),
])
final_pipeline.fit(X_train, y_train)
test_scores = prep.regression_metrics(y_test, final_pipeline.predict(X_test))
```

The snippets above are templates. They are not fitted project results.

## What the preprocessor does

`build_preprocessor` returns an unfitted scikit-learn `ColumnTransformer`.

- Numeric columns and ordered scales pass through unchanged, including `G1` and `G2` in Experiment B.
- Categorical and yes/no columns go through `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
- A category that is absent from the rows used to fit the encoder becomes a row of zeros at transform time. This matters if a rare level is missing from a fold.
- Every level gets its own column. For a yes/no variable, the two columns add to 1. scikit-learn will still fit a linear regression, but the separate coefficients are not uniquely interpretable. MAE and RMSE are still valid. These encoder options can be combined in scikit-learn, but unknown categories would then be indistinguishable from the reference level. The shared tree pipeline keeps every level. Notebooks 04, 08 and 11 instead use `drop="first", handle_unknown="error"` for linear models.
- The output is a pandas DataFrame. After fitting, `pipeline.named_steps["preprocessor"].get_feature_names_out()` gives the column names.
- No imputation step is included because the validated table has no missing values.
- No scaler is included. A linear model can add `StandardScaler` on the numeric columns inside that model's own pipeline if you want it. Fit the scaler inside the pipeline, on the same training rows as the model. Trees do not need it.

The code examples use linear regression only to show the pattern. The shared module does not train or save a model.
