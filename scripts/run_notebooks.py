"""Execute notebooks from any working directory; default to the extension only."""
import argparse
import importlib.metadata
import json
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--all', action='store_true', help='rerun 01–12, including expensive model grids')
parser.add_argument('--validation', action='store_true', help='run the independent validation and threshold notebook')
args = parser.parse_args()
paths = sorted((ROOT / 'notebooks').glob('*.ipynb')) if args.all else [ROOT / 'notebooks/11_extended_analysis.ipynb']
if args.validation and not args.all:
    paths = [ROOT / 'notebooks/12_validation.ipynb']
for path in paths:
    print(f'Executing {path.name}', flush=True)
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(notebook, timeout=3600, kernel_name='python3', resources={'metadata': {'path': str(ROOT)}}).execute()
    nbformat.write(notebook, path)
    print(f'Saved {path.name}', flush=True)

    if path.name == '11_extended_analysis.ipynb':
        packages = ['numpy', 'pandas', 'scikit-learn', 'joblib', 'nbformat', 'nbclient', 'ipykernel', 'jupyter']
        versions = {'python': sys.version.split()[0], **{p: importlib.metadata.version(p) for p in packages}}
        (ROOT / 'results/extended/execution_environment.json').write_text(json.dumps(versions, indent=2) + '\n')
