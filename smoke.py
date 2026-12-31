from train import *
from run import score
torch.set_num_threads(1)
for seed in SEEDS:
    t,v,e=data(seed)
    x,y=slots(t,seed+10000)
    assert x.shape==(8000,20) and y.shape==(8000,10)
    assert torch.equal(x[:,1:11][y!=-100],t.flatten())
    assert torch.equal(y[y!=-100],t.flatten()+35)
    assert torch.equal(x[:,11:],y[:,:-1].masked_fill(y[:,:-1]==-100,PAD))
    assert torch.equal((y!=-100).sum(1),torch.full((8000,),5))
    assert ((x[:,1:11]==PAD)==(y==-100)).all()
    assert torch.equal(batch(e)[0][:,1:11],e)
t,v,e=data(42)
inits=[]
for arm in ARMS:
    torch.manual_seed(42)
    m=BracketLM(72,256,4,2,arm,.1)
    assert m.nparams()==1614848
    inits.append(digest(m))
    opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=.01,fused=True)
    for x,y in (batch(t[:64]),slots(t[:64],10042)):
        m.train()
        opt.zero_grad()
        z=m(x)[:,-y.size(1):]
        loss=F.cross_entropy(z.reshape(-1,72),y.flatten())
        loss.backward()
        opt.step()
        assert torch.isfinite(loss)
        assert len(score(m,(x,y))['correct_by_rank'])==5
assert len(set(inits))==1
print('Slot, input, loss, optimizer and matched initialization checks pass.')
