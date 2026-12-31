"""Verify original tensors and perform a one-update diagnostic on CPU."""
import hashlib, io, contextlib, pathlib, re, json, sys
import torch
import numpy as np
from torch.nn import functional as F
from model import BracketLM
from train import data,batch,digest

ROOT=pathlib.Path(__file__).resolve().parent
ARCHIVE='26046a6af2a5ded525ce8429898e0eebf8d33cac512378e0de71b64eadda2b03'
CELLS=[
    "3ebcf773b6d0b543a4f31c91c7a327f8dfdd03bf6e33dbe9fc4546f72700bef9",
    "52fb5534cc8ed0f5fb74f6fdd9dac7ff0f0fade15162f1912d3a4972f834a44c",
    "18662c027b5172528b895e31a525e658d6c357f6e70c12f4ee2bfbda860c8d04",
    "310eca9a041b2b90ac3043a99f4a97a4588ca863b45f44d6717f27aa14e725c0",
    "8f2a2f5a8438a434077491f46889f9763543d75ddadd3d4b14c8fbc755b69cf6"
]

def check_source(notebook=None):
    source=(ROOT/'archived_cells.py').read_text()
    parts=[t.removesuffix('\n') for t in re.split(r'^# %% Archived cell [1-5]\n',source,flags=re.M)[1:]]
    assert [hashlib.sha256(t.encode()).hexdigest() for t in parts]==CELLS
    if notebook is not None:
        raw=pathlib.Path(notebook).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==ARCHIVE
        assert parts==[''.join(c['source']) for c in json.loads(raw)['cells'][1:6]]

def main():
    check_source(sys.argv[1] if len(sys.argv)>1 else None)
    torch.set_num_threads(1)
    with contextlib.redirect_stdout(io.StringIO()):
        import archived_cells as old
    counts={}
    for d in [32,64,128,256]:
        m={}
        for scheme in ('alibi','rope','nope'):
            torch.manual_seed(42)
            m[scheme]=old.BracketLM(72,d,4,2,scheme,0.1)
        counts[d]={k: v.nparams() for k,v in m.items()}
        assert counts[d]['alibi']==counts[d]['nope']==counts[d]['rope']-512*d
        A=dict(m['alibi'].named_parameters()); R=dict(m['rope'].named_parameters())
        assert set(R)-set(A)=={'pos.weight'}
        assert all(A[k].shape==R[k].shape for k in A)
        assert not torch.equal(A['tok.weight'],R['tok.weight'])
    np.random.seed(42)
    x,y=old.make_dataset(64, 5, 'cross_serial')
    xt,yt=old.make_dataset(64,10,'cross_serial')
    h=m['rope']
    opt=torch.optim.AdamW(h.parameters(),lr=3e-4,weight_decay=0.01)
    x0=h.pos.weight.detach().clone()
    loss=F.cross_entropy(h(x).reshape(-1,72),y.flatten());loss.backward()
    rows=h.pos.weight.grad.abs().sum(-1).nonzero().flatten().tolist()
    assert rows==list(range(10))
    torch.nn.utils.clip_grad_norm_(h.parameters(),1.0);opt.step()
    assert torch.equal(h.pos.weight.detach()[10:],x0[10:]*(1-3e-4*0.01))
    h.eval()
    with torch.no_grad():
        truth=h(xt)[yt!=-100]
        h.pos.weight[10:20].zero_()
        zero_heldout=h(xt)[yt!=-100]
        h.pos.weight.zero_()
        zero_all=h(xt)[yt!=-100]
        h.pos=None
        pure=h(xt)[yt!=-100]
        assert torch.equal(pure,zero_all)
        assert not torch.equal(truth,zero_heldout)
    torch.manual_seed(42)
    ref=old.BracketLM(72,256,4,2,'rope').eval()
    torch.manual_seed(42)
    hy=BracketLM(72,256,4,2,'rope_abs').eval()
    assert digest(ref)==digest(hy)
    assert tuple(hy.pos.weight.shape)==(512,256)
    with torch.no_grad():
        assert torch.equal(ref(xt),hy(xt))
    for tag in ('alibi','rope','nope'):
        torch.manual_seed(42)
        arm=BracketLM(72,256,4,2,tag).eval()
        assert digest(arm)==digest(m['alibi'])
        assert arm.pos is None
        if tag=='rope':
            assert all(b.attn.rope is not None for b in arm.blocks)
            assert not any('rope' in k for k,_ in arm.named_parameters())
    np.random.seed(42)
    for matrix in data(42):
        d=matrix.shape[1]
        ox,oy=old.make_dataset(len(matrix),d,'cross_serial')
        nx,ny=batch(matrix)
        assert torch.equal(ox[:,:-1],nx) and torch.equal(oy[:,d:2*d],ny)
        assert (oy[:,:d]==-100).all() and (oy[:,-1]==-100).all()
    print(json.dumps(dict(source_sha256=ARCHIVE,original_names_and_counts=counts,
        train_queries=(y[0]!=-100).nonzero().flatten().tolist(),
        train_grad_rows=rows,test_queries=(yt[0]!=-100).nonzero().flatten().tolist(),
        rows_10_onward_decay_only=True,
        changed_argmax_after_zeroing_rows_10_to_19=int((truth.argmax(-1)!=zero_heldout.argmax(-1)).sum()),
        positions=len(truth),zero_table_equals_removed=True,implementation_matches_hybrid=True,
        torch=str(torch.__version__),numpy=np.__version__),indent=2))

if __name__=='__main__':
    main()
