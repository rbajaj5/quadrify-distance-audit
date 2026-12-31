"""Run a single seed or the whole benchmark. Scores are integer counts."""
import argparse, json, pathlib, hashlib
import torch
from train import data,batch,slots,digest,fit,SEEDS,ARMS,BracketLM,D

@torch.no_grad()
def score(model,xy):
    x,y=xy
    hits=[]
    model.eval()
    for b,t in zip(x.split(128),y.split(128)):
        pred=model(b)[:,-t.shape[1]:].argmax(-1)
        hits.append((pred==t)[t!=-100].view(len(t),-1))
    ok=torch.cat(hits)
    return dict(examples=len(ok),correct_by_rank=ok.sum(0).tolist(),
                all_correct=int(ok.all(1).sum()))

def one(protocol,seed,arm,cache,device):
    path=cache/f'{protocol}-{seed}-{arm}.pt'
    if not path.exists():
        fit(arm,seed,cache,device,protocol)
    params,record=torch.load(path,map_location='cpu',weights_only=True)
    assert (record['protocol'],record['seed'],record['arm'])==(protocol,seed,arm)
    torch.manual_seed(seed)
    model=BracketLM(72,D,4,2,arm,0.1)
    assert record['initial']==digest(model)
    model.load_state_dict(params)
    assert record['selected']==digest(model)
    _,val,opens=data(seed)
    val_xy=batch(val) if protocol=='compact' else slots(val,seed+20000)
    assert sum(score(model,val_xy)['correct_by_rank'])==record['valid_hits']
    record['test_sha256']=hashlib.sha256(opens.numpy().tobytes()).hexdigest()
    record['d10']=score(model,batch(opens))
    record['d5']=score(model,batch(opens[:,:5]))
    record['d5_slots']=score(model,slots(opens[:,:5],seed+30000))
    return record

def worker(index,workers,seed,cache,device,output):
    jobs=[(p,a) for p in ('compact','matched') for a in ARMS]
    for i,(p,a) in enumerate(jobs):
        if i%workers!=index: continue
        record=one(p,seed,a,cache,device)
        dst=output/f'{seed}-{p}-{a}.json'
        dst.write_text(json.dumps(record,sort_keys=True)+'\n')
        print('result',seed,p,a,sum(record['d10']['correct_by_rank']),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--cache',type=pathlib.Path,default=pathlib.Path('cache'))
    ap.add_argument('--out',type=pathlib.Path,default=pathlib.Path('raw'))
    ap.add_argument('--seed',type=int,choices=SEEDS)
    ap.add_argument('--workers',type=int,default=1,choices=(1,2,3,4,5,6))
    ap.add_argument('--device',default='cpu')
    args=ap.parse_args()
    torch.set_num_threads(1)
    for folder in (args.cache,args.out): folder.mkdir(exist_ok=True,parents=True)
    for s in SEEDS if args.seed is None else [args.seed]:
        rest=(args.workers,s,args.cache,args.device,args.out)
        if args.workers==1: worker(0,*rest)
        else:
            assert args.device=='cpu'
            torch.multiprocessing.start_processes(worker,args=rest,nprocs=args.workers,start_method='fork')
