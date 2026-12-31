"""Secondary paired contrasts in percentage points. No refitting or selection."""
from csv import DictReader, writer
from pathlib import Path
from statistics import mean,stdev
from itertools import combinations
import math,sys

def report(folder):
    with (folder/'scores.csv').open() as f:
        rows=list(DictReader(f))
    arms=['alibi','rope','nope']
    seeds=sorted(set(int(r['seed']) for r in rows))
    obs={(int(r['seed']),r['protocol'],r['arm']):r for r in rows}
    assert len(obs)==len(rows)==120 and len(seeds)==20
    def acc(seed,protocol,arm): return 100*float(obs[seed,protocol,arm]['d10'])
    def dx(seed,arm): return acc(seed,'matched',arm)-acc(seed,'compact',arm)
    with (folder.parent/'contrasts.csv').open('w',newline='') as f:
        w=writer(f,lineterminator='\n')
        w.writerow(['matched_minus_compact','n','mean_pp','sd','lower','upper','positive','zero','negative'])
        for a,b in [(a,None) for a in arms]+list(combinations(arms,2)):
            changes=[round(dx(s,a)-(dx(s,b) if b else 0),6) for s in seeds]
            label=a+'-'+b if b else a
            avg,sd=mean(changes),stdev(changes)
            delta=2.093024054408263*sd/math.sqrt(len(seeds))
            w.writerow([label,len(changes),*[round(v,6) for v in (avg,sd,avg-delta,avg+delta)],
                    sum(c>0 for c in changes),changes.count(0),sum(c<0 for c in changes)])
    for p in ['compact','matched']:
        for a in arms:
            s=[obs[seed,p,a] for seed in seeds]
            print(p,a,'n_perfect',sum(float(r['validation'])==1 for r in s),
                'selected epochs',sorted(int(r['best_epoch']) for r in s),
                'ID d5 mean',round(100*mean(float(r['d5' if p=='compact' else 'd5_slots']) for r in s),3),
                'test range',[round(f(100*float(r['d10']) for r in s),3) for f in (min,max)],
                'd10 mean by rank',[round(100*mean(float(r['close'+str(i)]) for r in s),2) for i in range(1,11)])
    print((folder.parent/'contrasts.csv').read_text())
if __name__=='__main__':
    report(Path(sys.argv[1]) if len(sys.argv)>1 else Path('results'))
