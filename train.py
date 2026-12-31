"""Cross-serial prediction. Shared inputs and initial trainable tensors within seed."""
import argparse, hashlib, pathlib, time
import numpy as np
import torch
from torch.nn import functional as F
from model import BracketLM

SEEDS = [42,123,456] + list(range(1000,1017))
ARMS = ('alibi','rope','nope')
V, BOS, PAD = 35,70,71
D = 256

def data(seed):
    rng = np.random.RandomState(seed)
    return [torch.from_numpy(rng.randint(0,V,(n,d))) for n,d in [(8000,5),(1000,5),(2000,10)]]

def batch(opens, gap=0, fill=BOS):
    n,d = opens.shape
    x = torch.cat([opens.new_full((n,1),BOS),opens,opens.new_full((n,gap),fill),opens[:,:-1]+V],1)
    return x, opens+V

def slots(opens, seed):
    """All pairs have lag 10. Sample five distinct active slots out of ten."""
    n,d=opens.shape
    assert d==5
    rng=np.random.RandomState(seed)
    idx=torch.from_numpy(rng.random_sample((n,10)).argsort(1)[:,:5].copy()).sort(1).values
    src=opens.new_full((n,10),PAD).scatter_(1,idx,opens)
    tgt=opens.new_full((n,10),-100).scatter_(1,idx,opens+V)
    history=tgt[:,:-1].masked_fill(tgt[:,:-1]==-100,PAD)
    x=torch.cat((opens.new_full((n,1),BOS),src,history),1)
    return x,tgt

def digest(model):
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@torch.no_grad()
def validate(model, x, y):
    model.eval()
    return sum((model(b)[:,-t.shape[1]:].argmax(-1)==t).sum().item() for b,t in zip(x.split(128),y.split(128)))

def fit(arm, seed, cache, device='cpu', protocol='compact'):
    torch.manual_seed(seed)
    train,val,_=data(seed)
    if protocol=='matched':
        x,y=slots(train,seed+10000)
        vx,vy=slots(val,seed+20000)
    else:
        assert protocol=='compact'
        x,y=batch(train)
        vx,vy=batch(val)
    x,y,vx,vy = (t.to(device) for t in (x,y,vx,vy))
    model=BracketLM(72,D,4,2,arm,0.1).to(device)
    initial=digest(model)
    assert model.nparams()==1614848 and model.pos is None
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=0.01,fused=True)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,20)
    best=-1
    history=[]
    start=time.monotonic()
    for epoch in range(1,21):
        model.train()
        tot=0.
        for idx in torch.randperm(len(x)).split(64):
            opt.zero_grad(set_to_none=True)
            pred=model(x[idx])[:,-y.shape[1]:]
            loss=F.cross_entropy(pred.reshape(-1,72),y[idx].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            opt.step()
            tot+=loss.item()
        scheduler.step()
        valid=validate(model,vx,vy)
        history.append([epoch,tot/125,valid])
        if valid>best:
            best=valid
            best_epoch=epoch
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        print(seed,arm,epoch,round(tot/125,4),valid,round(time.monotonic()-start,1),flush=True)
        if best==5000:
            break # The earliest maximizer cannot change.
    model.load_state_dict(state)
    meta=dict(protocol=protocol,arm=arm,seed=seed,width=D,parameters=model.nparams(),initial=initial,selected=digest(model),
        best_epoch=best_epoch,valid_hits=best,history=history,torch=str(torch.__version__),
        numpy=str(np.__version__),device=device,threads=torch.get_num_threads())
    path=pathlib.Path(cache)/f'{protocol}-{seed}-{arm}.pt'
    torch.save((state,meta),path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)

