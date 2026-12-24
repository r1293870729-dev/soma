"""Additional acceptance check for a V5 winner. This module cannot access probe outcomes."""
from editor5 import *
RULE=G.get('plans/replication.json')['guard']
def paired_ridge(edited,base,target,old=False):
    """Two held-out halves. Fit centering, scaling, and ridge on the other half only."""
    n=len(target)
    assert n%RULE['blocks']==0 and n%2==0 and n==len(edited)==len(base)
    assert all(z.ndim==2 and np.isfinite(z).all() for z in (edited,base,target))
    errors=[np.empty(n,dtype=np.float64),np.empty(n,dtype=np.float64)]
    for fold in (0,1):
        sl=[slice(0,n//2),slice(n//2,n)]
        test,train=sl[fold],sl[1-fold]
        y=target-target[train].mean(0)
        if old:y=y/np.maximum(y[train].std(0),RULE['std_floor'])
        scale=float(np.square(y[test]).sum(1).mean())
        if scale<=1e-16:raise ValueError('degenerate target')
        for features,loss in zip((edited,base),errors):
            x=(features-features[train].mean(0))/np.maximum(features[train].std(0),RULE['std_floor'])
            a=x[train]
            w=np.linalg.solve(a.T@a+RULE['ridge']*np.eye(x.shape[1]),a.T@y[train])
            loss[test]=np.square(y[test]-x[test]@w).sum(1)/scale
    e,b=[v.reshape(RULE['blocks'],-1).mean(1)for v in errors]
    z=b-e
    assert np.isfinite(z).all()
    return dict(edit=e.tolist(),null=b.tolist(),delta=float(z.mean()),se=float(z.std(ddof=1)/math.sqrt(len(z))))
def rule(cur,old):
    return bool(cur['delta']>0 and old['delta']>=-RULE['old_se']*old['se'])
@torch.no_grad()
def embed(model,x,dev):
    mode=model.training
    try:
        model.eval();vs=[]
        for b in x.split(128):
            c,_,r,_=model.encode(b.to(dev))
            vs.append(torch.cat([c,r],1).cpu().double())
        return torch.cat(vs).numpy()
    finally:model.train(mode)
def compare(x,anchor,parent,edited,base,dev):
    now=paired_ridge(embed(edited,x,dev),embed(base,x,dev),x.double().flatten(1).numpy())
    old=paired_ridge(embed(edited,anchor,dev),embed(base,anchor,dev),embed(parent,anchor,dev),old=True)
    return dict(current=now,anchor=old,keep=rule(now,old))
def inspect6(d,t,policy):
    # Perform unmodified V5 search once. Do not use its holdout audit value here.
    rec,win,null=inspect5(d,t,policy)
    rec['guard']=None
    if win is None:return rec,win,null
    start=time.monotonic()
    with isolated():
        h0=[state(z)for z in (win,null)]
        m,_,shot=source_state(d,t)
        assert shot['file_hash']==rec['pre_file'] and t>500
        x,k=d.role('future',t,RULE['current_n'])
        anchor,u=d.role('white',500,RULE['anchor_n'])
        assert digest(u)==read(d.folder/'ready.json')['ref']['role_hash']['white']
        ids=list(k)+list(u)
        for r in ('warm','eval','audit'):
            _,i=d.role(r,t,256)
            assert digest(i)==rec['bank_keys'][r]
            ids+=list(i)
        assert len(ids)==len(set(ids))==1536
        z=compare(x,anchor,m.to(d.dev),win.m,null.m,d.dev)
        assert h0==[state(tr)for tr in (win,null)]
        z.update(current_hash=digest(k),anchor_hash=digest(u),at=t,old_at=500,
            encoder_rows=2*len(x)+3*len(anchor),seconds=time.monotonic()-start)
        rec['guard']=z
    return rec,win,null
def tests():
    rng=np.random.default_rng(331)
    x=rng.normal(size=(256,7));y=rng.normal(size=(256,7))
    a=paired_ridge(x,y,x);b=paired_ridge(y,x,x)
    assert a['delta']>.8 and abs(a['delta']+b['delta'])<1.e-12
    tie=paired_ridge(x,x,x,True)
    assert not rule(tie,tie)and rule(a,tie) and not rule(a,b) and not rule(b,a)
    rot,_=np.linalg.qr(rng.normal(size=(7,7)))
    assert paired_ridge(x@rot,y,x,True)['delta']>.8
    scaled=paired_ridge(x*3+4,y*2,x,True)
    assert abs(scaled['delta']-paired_ridge(x,y,x,True)['delta'])<1.e-10
    print('PASS input linear readout, identity tie, harmful old representation, affine scaling, rotation',flush=True)

