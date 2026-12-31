"""Independently check released run records, scores and paired summaries.

Usage: python check_summary.py results
Uses only the standard library. It checks the arithmetic and internal consistency
of the recorded counts. It cannot reconstruct predictions from a model digest.
"""
import argparse
import csv
import json
import re
from decimal import Decimal as D, getcontext
from itertools import product
from pathlib import Path

getcontext().prec = 40
SEEDS = (42, 123, 456, *range(1000, 1017))
ARMS = ('alibi', 'rope', 'nope')
CONDITIONS = ('compact', 'matched')
METRICS = ('d10', 'd10_all', 'd5', 'd5_slots')
COMPARISONS = (*ARMS, 'alibi-rope', 'alibi-nope', 'rope-nope')
EXPECTED = set(product(SEEDS, CONDITIONS, ARMS))
T975_DF19 = D('2.093024054408263')


def require(test, reason):
    if not test:
        raise ValueError(reason)


def csv_rows(path):
    with path.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        require(len(set(columns)) == len(columns), f'{path} has repeated columns')
        for row in reader:
            require(None not in row and None not in row.values(), f'{path} malformed row')
            yield row


def verify_counts(row):
    history = row['history']
    require(1 <= len(history) <= 20, 'epoch count')
    for i, (epoch, loss, hits) in enumerate(history, 1):
        require(epoch == i and D(loss).is_finite() and loss >= 0, 'loss or epoch')
        require(type(hits) is int and 0 <= hits <= 5000, 'validation count')
        require(hits < 5000 or i == len(history), 'continued past perfect validation')
    counts = [h[2] for h in history]
    require(len(counts) == 20 or counts[-1] == 5000, 'premature stopping')
    require(row['best_epoch'] == 1 + counts.index(max(counts)), 'checkpoint choice')
    require(row['valid_hits'] == max(counts), 'best validation count')
    scores = {'best_epoch': D(row['best_epoch']), 'validation': D(max(counts)) / 5000}
    for name, nclose in (('d5', 5), ('d5_slots', 5), ('d10', 10)):
        result = row[name]
        hits, complete = result['correct_by_rank'], result['all_correct']
        require(result['examples'] == 2000 and len(hits) == nclose, name + ' size')
        require(all(type(h) is int and 0 <= h <= 2000 for h in [*hits, complete]),
                name + ' invalid count')
        misses = [2000 - h for h in hits]
        require(max(misses) <= 2000 - complete <= sum(misses), name + ' infeasible counts')
        scores[name] = D(sum(hits)) / (2000 * nclose)
        if name == 'd10':
            scores['d10_all'] = D(complete) / 2000
            for rank, hit in enumerate(hits, 1):
                scores[f'close{rank}'] = D(hit) / 2000
    return scores


def verify(folder):
    scores, starts, tests, chosen = {}, {}, {}, set()
    with (folder / 'runs.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line, parse_float=D)
            seed = r['seed']
            k = seed, r['protocol'], r['arm']
            require(k in EXPECTED and k not in scores, f'unexpected or duplicate {k}')
            require((r['width'], r['parameters']) == (256, 1614848), f'model size {k}')
            for tag in ('initial', 'selected', 'test_sha256'):
                require(re.fullmatch('[a-f0-9]{64}', r[tag]), f'{tag} digest {k}')
            for grouped, tag in ((starts, 'initial'), (tests, 'test_sha256')):
                require(grouped.setdefault(seed, r[tag]) == r[tag], f'unpaired {tag} {k}')
            require(r['selected'] not in chosen and r['selected'] != r['initial'],
                    f'checkpoint duplicate or unchanged {k}')
            chosen.add(r['selected'])
            scores[k] = verify_counts(r)
    require(scores.keys() == EXPECTED, f'missing runs {EXPECTED - scores.keys()}')
    for grouped in (starts, tests):
        require(len(set(grouped.values())) == 20, 'seed digest collision')
    remaining = EXPECTED.copy()
    for r in csv_rows(folder / 'scores.csv'):
        k = int(r['seed']), r['protocol'], r['arm']
        require(k in remaining, f'duplicate or unexpected scores {k}')
        remaining.remove(k)
        for name, value in scores[k].items():
            require(D(r[name]) == value, f'score mismatch {k} {name}')
    require(not remaining, f'missing scores {remaining}')
    remaining = set(product(CONDITIONS, METRICS, COMPARISONS))
    for r in csv_rows(folder / 'summary.csv'):
        p, m, label = r['protocol'], r['metric'], r['arm_or_paired_difference']
        key = p, m, label
        require(key in remaining, f'duplicate or unexpected summary {key}')
        remaining.remove(key)
        a, _, b = label.partition('-')
        values = [100 * (scores[s, p, a][m] - (scores[s, p, b][m] if b else 0))
                  for s in SEEDS]
        require(int(r['n']) == 20, f'sample size {key}')
        mean = sum(values) / 20
        sd = ((sum(y*y for y in values) - 20*mean*mean) / 19).sqrt()
        half = T975_DF19 * sd / D(20).sqrt()
        for field, number in zip(('mean_percent_or_pp', 'sample_sd', 'ci95_low', 'ci95_high'),
                                 (mean, sd, mean - half, mean + half)):
            # Six-decimal CSV rounding plus the truncated t constant in aggregate.py.
            require(abs(D(r[field]) - number) <= D('0.000000511'),
                    f'summary mismatch {key} {field}')
        signs = [sum(y > 0 for y in values), values.count(0), sum(y < 0 for y in values)]
        expected = list(map(str, signs)) if b else ['', '', '']
        require([r[c] for c in ('positive', 'ties', 'negative')] == expected, f'signs {key}')
    require(not remaining, f'missing summaries {remaining}')
    print('Checked 120 run records, 120 score rows and 48 summary rows across 20 paired seeds.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    verify(parser.parse_args().results)
