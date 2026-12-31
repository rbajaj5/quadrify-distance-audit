"""Aggregate complete six-cell blocks. Unit of uncertainty is the paired seed."""
import csv,hashlib,itertools,json,math,pathlib,random,statistics,sys
from collections import defaultdict

SEEDS=[42,123,456]+list(range(1000,1017))
ARMS=['alibi','rope','nope']
PROTOCOLS=['compact','matched']
METRICS=['d10','d5','d5_slots']
def load(raw):
    rows=[]
    for f in sorted(pathlib.Path(raw).glob('*.json')):
        rows.append(json.loads(f.read_text()))
    return rows

def interval(values):
    m=statistics.mean(values)
    sd=statistics.stdev(values)
    margin=2.093024054*sd/math.sqrt(len(values))
    return [round(v,6) for v in (m,sd,m-margin,m+margin)]

def check(rows):
    keys=[(r['seed'],r['protocol'],r['arm']) for r in rows]
    assert len(keys)==len(set(keys))==120
    assert set(keys)==set(itertools.product(SEEDS,PROTOCOLS,ARMS))
    for s in SEEDS:
        block=[r for r in rows if r['seed']==s]
        assert len({r['initial'] for r in block})==1
        assert len({r['test_sha256'] for r in block})==1
    assert len({r['initial'] for r in rows})==len(SEEDS)
    assert len({r['test_sha256'] for r in rows})==len(SEEDS)
    assert len({r['selected'] for r in rows})==120
    for r in rows:
        assert r['parameters']==1614848 and r['width']==256
        hist=r['history']
        assert 1<=len(hist)<=20 and (len(hist)==20 or hist[-1][-1]==5000)
        assert [h[0] for h in hist]==list(range(1,len(hist)+1))
        assert all(math.isfinite(h[1]) and 0<=h[2]<=5000 for h in hist)
        best=max(hist,key=lambda h:h[-1])
        assert r['best_epoch']==best[0] and r['valid_hits']==best[-1]
        for metric in METRICS:
            v=r[metric]
            n,h,k=v['examples'],v['correct_by_rank'],v['all_correct']
            assert n==2000 and len(h)==(10 if metric=='d10' else 5)
            assert all(isinstance(x,int) and 0<=x<=n for x in h)
            assert max(0,sum(h)-(len(h)-1)*n)<=k<=min(h)
    return sorted(rows,key=lambda r:(r['seed'],r['protocol'],r['arm']))

def write(rows,out):
    rows=check(rows)
    out=pathlib.Path(out)
    out.mkdir(exist_ok=True,parents=True)
    with (out/'runs.jsonl').open('w') as f:
        for r in rows: f.write(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n')
    vals={}
    with (out/'scores.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['seed','protocol','arm','best_epoch','validation','d10','d10_all','d5','d5_slots']+[f'close{i+1}' for i in range(10)])
        for r in rows:
            s,p,a=r['seed'],r['protocol'],r['arm']
            def acc(m):
                h=r[m]['correct_by_rank']
                return sum(h)/(2000*len(h))
            values=[acc('d10'),r['d10']['all_correct']/2000,acc('d5'),acc('d5_slots')]
            w.writerow([s,p,a,r['best_epoch'],r['valid_hits']/5000]+values+[h/2000 for h in r['d10']['correct_by_rank']])
            for m,v in zip(['d10','d10_all','d5','d5_slots'],values):
                vals[p,a,s,m]=100*v
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['protocol','metric','arm_or_paired_difference','n','mean_percent_or_pp','sample_sd','ci95_low','ci95_high','positive','ties','negative'])
        for p,m in itertools.product(PROTOCOLS,['d10','d10_all','d5','d5_slots']):
            for a,b in [(a,None) for a in ARMS]+list(itertools.combinations(ARMS,2)):
                vs=[vals[p,a,s,m]-(0 if b is None else vals[p,b,s,m]) for s in SEEDS]
                sign=[sum(v>0 for v in vs),vs.count(0),sum(v<0 for v in vs)] if b else ['']*3
                w.writerow([p,m,a if not b else a+'-'+b,len(vs)]+interval(vs)+sign)
    print((out/'summary.csv').read_text())

if __name__=='__main__':
    src=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'raw')
    data=load(src) if src.is_dir() else [json.loads(line) for line in src.read_text().splitlines()]
    write(data,sys.argv[2] if len(sys.argv)>2 else 'results')
