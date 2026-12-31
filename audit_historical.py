"""Rebuild the original March JSON byte stream from historical.csv and audit its counts."""
import csv
import hashlib
import itertools
import json
import statistics
import sys
from pathlib import Path

SOURCE_SHA256 = 'cb0b23f882e6663932ec3d96aee56b526a8e0c03e1a24a71050ab6938efcb69a'
WIDTHS = 32, 64, 128, 256
METHODS = 'alibi', 'quadrify', 'cubify', 'quartify', 'rope'
PATTERNS = 'cross_serial', 'nested', 'sequential'
SEEDS = 42, 123, 456


def audit(path):
    with path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for name in ('n_embd', 'n_params', 'seed'):
            row[name] = int(row[name])
        for name in ('best_val_acc', 'extrap_test_acc'):
            row[name] = float(row[name])
    original = json.dumps(rows, indent=2).encode('utf-8')
    if hashlib.sha256(original).hexdigest() != SOURCE_SHA256:
        raise ValueError('Reconstructed JSON differs from the archived original')
    print(f'Original JSON verified, SHA-256 {SOURCE_SHA256}')
    keys = ('n_embd', 'pos_type', 'pattern', 'seed')
    records = {tuple(row[k] for k in keys): row for row in rows}
    if len(records) != len(rows) or set(records) != set(
            itertools.product(WIDTHS, METHODS, PATTERNS, SEEDS)):
        raise ValueError('Repeated, missing or unexpected run')
    for (width, method, _, _), row in records.items():
        expected = 24 * width**2 + (676 if method == 'rope' else 164) * width
        if row['n_params'] != expected:
            raise ValueError(f'Count mismatch for {row}')
    print(f'{len(rows)} runs verified. The count difference is 512 times the width.')
    print('The counts alone cannot identify the extra tensors or establish their use.')
    print('width  task              ALiBi   RoPE+abs    gap (pp)')
    for width, pattern in itertools.product(WIDTHS, PATTERNS):
        a, b = (100 * statistics.mean(
            records[width, method, pattern, s]['extrap_test_acc'] for s in SEEDS
        ) for method in ('alibi', 'rope'))
        print(f'{width:5}  {pattern:14} {a:8.3f}% {b:8.3f}% {a - b:9.3f}')


if __name__ == '__main__':
    audit(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name('historical.csv'))
