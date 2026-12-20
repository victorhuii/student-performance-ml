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
group = parser.add_mutually_exclusive_group()
group.add_argument('--all', action='store_true', help='rerun 01–12 in one environment')
group.add_argument('--original', action='store_true', help='rerun 01–10 with requirements.txt')
group.add_argument('--validation', action='store_true', help='run notebook 12 after notebook 11')
args = parser.parse_args()
notebooks = ROOT / 'notebooks'
if args.all:
    paths = sorted(notebooks.glob('*.ipynb'))
elif args.original:
    paths = sorted(path for path in notebooks.glob('*.ipynb') if path.name[:2] in
                   {f'{number:02d}' for number in range(1, 11)})
elif args.validation:
    paths = [notebooks / '12_validation.ipynb']
else:
    paths = [notebooks / '11_extended_analysis.ipynb']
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
