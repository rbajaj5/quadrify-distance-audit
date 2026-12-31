"""Compare 120 independently retrieved public job log lines with the run records."""
from pathlib import Path
from datetime import datetime
import csv, json
ROOT=Path(__file__).resolve().parent
with (ROOT/'log_counts.csv').open() as f:
    counts=list(csv.DictReader(f))
reported={}
jobs={}
for r in counts:
    seed=int(r['seed'])
    assert jobs.setdefault(seed,int(r['github_job']))==int(r['github_job'])
    datetime.fromisoformat(r['logged_utc'].replace('Z','+00:00'))
    reported[seed,r['protocol'],r['arm']]=int(r['correct_of_20000'])
assert len(set(jobs.values()))==len(jobs)==20
assert len(counts)==len(reported)==120
records={}
for line in (ROOT/'results'/'runs.jsonl').read_text().splitlines():
    r=json.loads(line)
    key=(r['seed'],r['protocol'],r['arm'])
    assert key not in records
    records[key]=sum(r['d10']['correct_by_rank'])
assert records==reported
print('120/120 depth-10 totals agree with the archived GitHub log extract.')
