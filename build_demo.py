"""Turn a quick-mode training run into a self-contained browser experiment."""

import argparse
import json
from pathlib import Path

from portable import predict


def build(run, target):
    run, target = Path(run), Path(target)
    model = json.loads((run / 'model.json').read_text(encoding='utf-8'))
    metrics = json.loads((run / 'metrics.json').read_text(encoding='utf-8'))
    predict(model, 'TRANSFER', 640, 563, 251)
    if len(model['trees']) != 2 or metrics['selected']['depth'] != 2:
        raise ValueError('Use a --quick model for the two-tree demonstration')
    counts = [
        [int(metrics['windows'][split][key]) for key in ('normal', 'fraud')]
        for split in ('train', 'validation', 'test')
    ]
    payload = json.dumps({'model': model, 'counts': counts}, allow_nan=False, separators=(',', ':'))
    template = Path(__file__).with_name('demo.html').read_text(encoding='utf-8')
    if template.count('/* PAYLOAD */ null') != 1:
        raise ValueError('Expected exactly one model placeholder in demo.html')
    page = template.replace('/* PAYLOAD */ null', payload.replace('<', '\\u003c'))
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x', encoding='utf-8') as stream:
        stream.write(page)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Folder containing model.json and metrics.json')
    parser.add_argument('target', type=Path, help='New HTML file to create')
    args = parser.parse_args()
    build(args.run, args.target)
