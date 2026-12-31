"""Compare three additional local single-threaded CPU fits with the workflow."""
import json
from pathlib import Path
p=Path(__file__).resolve().parent
def records(path):
    return {r['seed']:r for r in map(json.loads,path.read_text().splitlines())
            if r['arm']=='rope' and r.get('protocol','compact')=='compact'}
local=records(p/'local_rope.jsonl')
workflow=records(p/'results'/'runs.jsonl')
assert set(local)=={42,123,456} and len(workflow)==20
for seed,r in local.items():
    w=workflow[seed]
    a,b=(sum(v['d10']['correct_by_rank']) for v in (r,w))
    assert r['best_epoch']==w['best_epoch']==1
    assert a==b
    print(seed,a,b,'identical rank counts',r['d10']==w['d10'],
          'identical initial parameters',r['initial']==w['initial'],
          'identical selected parameters',r['selected']==w['selected'])
