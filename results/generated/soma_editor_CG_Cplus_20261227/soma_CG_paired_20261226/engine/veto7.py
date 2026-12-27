"""Prospective operation-specific rules. Read only input, model and fixed banks."""
from veto6 import *
import veto6
STUDY=G.get('plans/study.json')
assert STUDY['guard']==RULE
def summary(block):
    return float(block.mean()),float(block.std(ddof=1)/math.sqrt(len(block)))

def redundancy(z,lv,j):
    # Can the remaining mean codes explain the deleted shared coordinate?
    # Use the learned posterior variance of that same coordinate as a noise scale.
    n=len(z)
    assert n%8==0 and lv.shape==(n,)
    y=z[:,j];x=np.delete(z,j,axis=1);loss=np.zeros(n)
    for tr,te in [(slice(0,n//2),slice(n//2,n)),(slice(n//2,n),slice(0,n//2))]:
        X=(x-x[tr].mean(0))/np.maximum(x[tr].std(0),RULE['std_floor'])
        Y=y-y[tr].mean()
        a=X[tr]
        b=np.linalg.solve(a.T@a+np.eye(a.shape[1])*RULE['ridge'],a.T@Y[tr])
        aug=np.vstack([a,np.eye(a.shape[1])*math.sqrt(RULE['ridge'])])
        ref=np.linalg.lstsq(aug,np.r_[Y[tr],np.zeros(a.shape[1])],rcond=None)[0]
        assert np.allclose(X[te]@b,X[te]@ref,rtol=1e-7,atol=1e-8)
        loss[te]=np.square(Y[te]-X[te]@b)
    loss=loss.reshape(8,-1).mean(1);noise=np.exp(lv).reshape(8,-1).mean(1)
    gap,se=summary(loss-noise)
    assert math.isfinite(gap+se)
    return dict(error=loss.tolist(),noise=noise.tolist(),delta=gap,se=se,ok=gap+se<=0)

def contrast(edited,base,w):
    y=(w[:,0]-w[:,1])[:,None]
    assert w.shape==(len(y),2)
    if any(float(x.var())<=1e-16 for x in np.split(y,2)):
        return dict(flat=True,ok=True)
    r=veto6.paired_ridge(edited,base,y,True)
    return dict(**r,flat=False,ok=r['delta']>=-r['se'])

def gates7(op,g,a):
    cur=g['current'];prior=g['anchor']
    checks={'anchor':prior['delta']>=-prior['se']}
    if op=='prune':
        checks.update(current=cur['delta']>0,redundant_now=a['current']['ok'],redundant_old=a['anchor']['ok'])
    elif op=='merge':
        checks.update(current=cur['delta']>0,route_now=a['current']['ok'],route_old=a['anchor']['ok'])
    elif op=='grow':
        checks.update(current=cur['delta']>=-cur['se'],live=a['var']>1e-12 and a['decoder_norm']>1e-6)
    elif op=='split':
        checks.update(routing=a['variance']>1e-12 and min(a['support'])>=1.)
    else:raise ValueError(op)
    return {k:bool(v) for k,v in checks.items()}

@torch.no_grad()
def stats7(model,x,dev):
    mode=model.training
    try:
        model.eval();rows=[]
        for b in x.split(128):
            c,l,r,_=model.encode(b.to(dev))
            rows.append([torch.cat((c,r),1),l,model.responsibilities(c)])
        return [torch.cat(g).cpu().double().numpy() for g in zip(*rows)]
    finally:model.train(mode)

def inspect7(d,t,policy):
    rec,win,null=inspect6(d,t,policy)
    rec['op_guard']=None
    if win is None:return rec,win,null
    start=time.monotonic()
    with isolated(),torch.no_grad():
        before=[state(tr)for tr in (win,null)]
        g=rec['guard'];op=rec['accepted']
        m,_,origin=source_state(d,t)
        assert origin['file_hash']==rec['pre_file']
        x,ids=d.role('future',t,RULE['current_n'])
        assert digest(ids)==g['current_hash']
        extra=len(x);a={}
        if op in ('prune','merge'):
            m=m.to(d.dev)
            old,u=d.role('white',500,RULE['anchor_n'])
            assert digest(u)==g['anchor_hash']
            extra=(len(x)+len(old))*(1 if op=='prune' else 3)
            for name,bank in [('current',x),('anchor',old)]:
                z,l,w=stats7(m,bank,d.dev)
                if op=='prune':
                    j=m.cids.index(int(rec['chosen']))
                    assert int(rec['chosen']) not in win.m.cids
                    a[name]=redundancy(z,l[:,j],j)
                else:
                    assert len(win.m.nids)==1 and len(m.nids)==2
                    a[name]=contrast(embed(win.m,bank,d.dev),embed(null.m,bank,d.dev),w)
        elif op=='grow':
            j=win.m.cids.index(int(rec['chosen']))
            assert int(rec['chosen']) not in m.cids
            a=dict(var=float(embed(win.m,x,d.dev)[:,j].var()),decoder_norm=float(win.m.input_proj.weight[:,j].norm()))
        else:
            assert op=='split'
            child,=set(win.m.nids)-set(m.nids)
            i,j=[win.m.nids.index(k)for k in (int(rec['chosen']),child)]
            w=stats7(win.m,x,d.dev)[2][:,[i,j]]
            a=dict(variance=float((w[:,0]-w[:,1]).var()),support=w.sum(0).tolist())
        tests=gates7(op,g,a)
        rec['op_guard']=dict(checks=tests,keep=all(tests.values()),op=op,detail=a,encoder_rows=extra,
                seconds=time.monotonic()-start)
        assert before==[state(tr)for tr in (win,null)]
    # Always run the V5 fork, even when one or both filters veto it.
    return rec,win,null

def tests7():
    tests()
    rng=np.random.default_rng(122201)
    z=rng.normal(size=(256,8));lv=np.full(256,-3.)
    assert not redundancy(z,lv,3)['ok']
    z[:,3]=z[:,4]
    assert redundancy(z,lv,3)['ok']
    w=np.ones((256,2))*.5
    assert contrast(z,z,w)['flat']
    w[:,0]=.5+.1*z[:,0];w[:,1]=1-w[:,0]
    assert not contrast(z[:,1:],z,w)['ok']
    g={'current':{'delta':-.01,'se':.02},'anchor':{'delta':0.,'se':0.}}
    assert all(gates7('grow',g,dict(var=1.,decoder_norm=.01)).values())
    assert not all(gates7('split',g,dict(variance=0.,support=[1.,200.])).values())
    assert not all(gates7('prune',g,dict(current={'ok':True},anchor={'ok':True})).values())
    print('PASS distinct and duplicate coordinates, routing, growth, compression safety',flush=True)
