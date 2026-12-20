"""Verify frozen artifacts, saved metrics, and the integrated extension."""
from pathlib import Path
import sys
import subprocess
import numpy as np
import pandas as pd
import nbformat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import preprocessing as prep

data = prep.load_clean_data()
pd.testing.assert_frame_equal(data, prep.load_raw_course('por'))
assert prep.validation_report(data)['result'].eq('Pass').all()
splits = prep.load_splits()
prep.check_splits(len(data), splits)
assert len(splits['train_idx']) == 519 and len(splits['test_idx']) == 130
assert (data.iloc[splits['train_idx']].G3 == 0).sum() == 13
assert (data.iloc[splits['test_idx']].G3 == 0).sum() == 2
saved = pd.read_csv(ROOT / 'results/modeling/final_test_predictions.csv')
comparison = pd.read_csv(ROOT / 'results/modeling/final_comparison.csv')
assert len(saved) == 1300
for (experiment, model), rows in saved.groupby(['experiment', 'model']):
    assert len(rows) == 130 and rows.row_index.is_unique
    assert set(rows.row_index) == set(splits['test_idx'])
    np.testing.assert_array_equal(rows.y_true, data.iloc[rows.row_index].G3)
    row = comparison.query('experiment == @experiment and model == @model').iloc[0]
    score = prep.regression_metrics(rows.y_true, rows.y_pred)
    np.testing.assert_allclose([score['RMSE'], score['MAE']], [row.test_rmse, row.test_mae], atol=1e-12)
flags = pd.read_csv(ROOT / 'results/extended/at_risk_flagging.csv')
for e, model, tp, n in [('A', 'Random forest', 8, 18), ('B', 'Gradient boosting', 12, 23)]:
    row = flags.query('experiment == @e and model == @model').iloc[0]
    assert row.true_positives == tp and row.n_flagged == n
    assert np.isclose(row.precision, tp / n)
lasso_predictions = pd.read_csv(ROOT / 'results/extended/lasso_test_predictions.csv')
lasso_summary = pd.read_csv(ROOT / 'results/extended/lasso_summary.csv')
for e, rows in lasso_predictions.groupby('experiment'):
    assert len(rows) == 130 and rows.row_index.is_unique
    assert set(rows.row_index) == set(splits['test_idx'])
    np.testing.assert_array_equal(rows.y_true, data.iloc[rows.row_index].G3)
    scores = prep.regression_metrics(rows.y_true, rows.y_pred)
    summary = lasso_summary.query('experiment == @e').iloc[0]
    np.testing.assert_allclose([scores['RMSE'], scores['MAE']], [summary.test_rmse, summary.test_mae], atol=1e-12)
for _, row in flags.iterrows():
    if row.model == 'Lasso':
        predictions = lasso_predictions.query('experiment == @row.experiment')
    else:
        model = {'Linear': 'linear_regression', 'Random forest': 'random_forest', 'Gradient boosting': 'gradient_boosting', 'Regression tree': 'regression_tree'}[row.model]
        predictions = saved.loc[(saved.experiment == row.experiment) & (saved.model == model)]
    actual = predictions.y_true.to_numpy() < 10
    flagged = predictions.y_pred.to_numpy() < 10
    tp = int((actual & flagged).sum())
    assert row.n_failing == actual.sum() and row.n_flagged == flagged.sum() and row.true_positives == tp
    np.testing.assert_allclose([row.recall, row.precision], [tp / actual.sum(), tp / flagged.sum()], atol=1e-12)
for path in (ROOT / 'notebooks').glob('*.ipynb'):
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    assert not any(o.output_type == 'error' for c in book.cells if c.cell_type == 'code' for o in c.outputs)
new = nbformat.read(ROOT / 'notebooks/11_extended_analysis.ipynb', as_version=4)
assert all(c.execution_count is not None for c in new.cells if c.cell_type == 'code')
validation_book = nbformat.read(ROOT / 'notebooks/12_validation.ipynb', as_version=4)
assert all(c.execution_count is not None for c in validation_book.cells if c.cell_type == 'code')
reproduction = pd.read_csv(ROOT / 'results/validation/reproduction_checks.csv')
assert len(reproduction) == 12 and reproduction.result.eq('Pass').all()
thresholds = pd.read_csv(ROOT / 'results/validation/threshold_sensitivity.csv')
assert len(thresholds) == 12 and thresholds.n_students.eq(519).all() and thresholds.n_failing.eq(85).all()
assert (thresholds.true_positives + thresholds.false_negatives).eq(85).all()
assert (thresholds.true_positives + thresholds.false_positives).eq(thresholds.n_flagged).all()
for _, group in thresholds.groupby('model'):
    group = group.sort_values('threshold')
    assert group.n_flagged.is_monotonic_increasing and group.true_positives.is_monotonic_increasing
# Check original artifacts against the original analysis commit when it is available.
original_revision = 'cdaae561389d28d4c3d21c97a199afe109a5b7dc'
original_available = (ROOT / '.git').exists() and subprocess.run(
    ['git', 'cat-file', '-e', f'{original_revision}^{{commit}}'],
    cwd=ROOT, capture_output=True,
).returncode == 0
if original_available:
    tracked = subprocess.check_output(
        ['git', 'ls-tree', '-r', '--name-only', original_revision, '--',
         'data', 'results/modeling', 'results/splits', 'figures', 'notebooks'],
        cwd=ROOT, text=True,
    ).splitlines()
    for name in tracked:
        original = subprocess.check_output(['git', 'show', f'{original_revision}:{name}'], cwd=ROOT)
        assert (ROOT / name).read_bytes() == original, f'Original artifact changed: {name}'
    print(f'PASS: {len(tracked)} original artifacts match the original analysis commit.')
else:
    print('Skipped original Git artifact comparison because the original commit is unavailable.')

print('PASS: data, saved splits, 1,300 original predictions and scores, flagging metrics, '
      'notebook schemas and saved execution outputs, 12 saved reproduction comparisons, and threshold counts.')
