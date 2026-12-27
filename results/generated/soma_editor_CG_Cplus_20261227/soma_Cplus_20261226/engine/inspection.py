"""Registered transaction on a read-only no-edit snapshot. No phase supplied to the decision."""
from operators4 import *
from contextlib import contextmanager
from topology import unscaled
@contextmanager
def isolated():
    cpu=torch.get_rng_state().clone();metal=torch.mps.get_rng_state().clone() if torch.backends.mps.is_available()else None
    step=C['optimizer']['lr']
    try:yield
    finally:
        C['optimizer']['lr']=step;torch.set_rng_state(cpu)
        if metal is not None:torch.mps.set_rng_state(metal)
def source_state(d,t):
    r=read(d.folder/'ready.json');row=r['snapshots'][str(t)]
    file=d.folder/f'scratch/{t}.pt'
    if sha(file)!=row['file_hash']:raise ValueError('parent hash mismatch')
    p=fileload(file);m=SOMA.unpack(p['model']);o=Adam.unpack(m,p['optimizer'])
    # Losslessly unpack the compact age field before indexed slot transfer.
    for group in o.s.values():
        old=group['age'];group['age']=old.to(torch.int64)
        assert torch.equal(group['age'].to(old.dtype),old)
    assert o.updates==t==p['step']
    if len(m.cids)!=4 or len(m.nids)!=2 or not torch.equal(m.A,torch.tensor([[0.,1.],[1.,0.]])):raise ValueError('failed-unregistered-architecture')
    registry(m,o)
    return m,o,row
def banks(d,t):
    q={};ids={};keys=[]
    for r in ['warm','eval','audit']:
        x,k=d.role(r,t,256);q[r]=x.to(d.dev);ids[r]=digest(k);keys+=k
    assert len(set(keys))==768
    return q,ids
def orderrows(d,t,i):
    return np.random.default_rng(seed_for('common-warm',d.name,t,i)).integers(0,256,64)
def warm(tr,x,d,t,from_i=0,to_i=20):
    with isolated():
        C['optimizer']['lr']=.00025
        for i in range(from_i,to_i):
            ix=torch.as_tensor(orderrows(d,t,i),device=d.dev)
            val=tr.update(x.index_select(0,ix),d.name,i,'match-'+str(t))
        if not torch.isfinite(val).all():raise FloatingPointError('warm-nonfinite')
        assert tr.steps==t+to_i
        return tr
@torch.no_grad()
def energy(m,x,d,t,role):
    # Compute all moments on the entire evaluation bank, never online history.
    assert len(x)==256
    eps=noise(m,d.name,role,t,len(x)).to(d.dev)
    j,v,_=objective(m,x,eps,history=None)
    cost=float(j)
    if not math.isfinite(cost):raise FloatingPointError('objective-not-finite')
    return cost
def snapshot_evidence(d,t):
    with isolated():
        m,o,info=source_state(d,t)
        w,_=d.role('warm',t,256)
        rows,bad=evidence(m.to(d.dev),w,st.make_obs(d).proj)
        return rows
def compact(z):
    return {k:v for k,v in z.items() if k not in ('new_B_column','direction')}
def transaction(d,t,cdf,delta,stress=False,fault=False):
    with isolated():
        start=time.monotonic()
        parent,opt,source=source_state(d,t)
        lock=digest([parent.pack(),opt.pack()])
        q,ids=banks(d,t);x,y,z=[q[r]for r in ('warm','eval','audit')]
        opmap=length(parent)
        model=SOMA.unpack(parent.pack()).to(d.dev)
        opts,bad=evidence(model,x,st.make_obs(d).proj)
        ordered=rank(opts,cdf)
        pre=energy(model,y,d,t,'J-eval')
        del model
        null=warm(Train(*copy_pair(parent,opt),device=d.dev),x,d,t)
        keep=energy(null.m,y,d,t,'J-eval')
        preview=keep-pre
        if fault:raise FloatingPointError('fault-after-null')
        logs=[];tx=None;pick=None;updates=20
        for q in ordered[:RULE['candidates']]:
            m,o,info=child(parent,opt,q,d.name,t)
            candidate=length(m);cost=penalty(opmap,candidate)
            temp=Train(m,o,device=d.dev);warm(temp,x,d,t);updates+=20
            val=energy(temp.m,y,d,t,'J-eval')
            raw=min(pre,keep)-val
            log=dict(**compact(q),child_K=candidate['K'],child_dc=candidate['dc'],gain=raw,penalty=cost,
                old_positive_only=RULE['lam']*unscaled(opmap,candidate),Jedit=val,net=raw-cost,passes=raw-cost>delta,
                next_L=candidate['L'],candidate_hash=state(temp),axes=info)
            logs.append(log)
            if log['passes'] and not pick:
                tx=temp;pick=log
                if not stress:break
        audit=None
        if tx is not None:
            audit=energy(null.m,z,d,t,'J-audit')-energy(tx.m,z,d,t,'J-audit')-pick['penalty']
            registry(*tx.snapshot())
        assert digest([parent.pack(),opt.pack()])==lock
        assert sha(d.folder/f'scratch/{t}.pt')==source['file_hash']
        result=dict(t=t,parent_hash=lock,pre_file=source['file_hash'],parent_unchanged=True,stream=source['stream'],observer=source['obs'],
            bank_keys=ids,arrival=t,updates=updates,extra_candidate_rows=updates*64,score_rows=256*(2+len(logs)+2*int(pick is not None)),
            seconds=time.monotonic()-start,null_state=state(null),pre=pre,keep=keep,J_null_gain=-preview,before=opmap,delta=delta,
            attempted=logs,neighbourhood=list(map(compact,ordered)),invalid=bad,accepted=pick['op']if pick else None,
            accepted_id=pick['id']if pick else None,audit=audit,net=pick['net']if pick else None,stress=stress)
        return result,tx,null
def measure_usage(m,x):
    with torch.no_grad():
        c,_,r,_=m.encode(x)
        base=m.decode(c,r)[0];cc=c.clone();cc[:,-1]=0
        delta=(base-m.decode(cc,r)[0]).square().mean().sqrt()
        return dict(last_spread=float(c[:,-1].std()),zero_ablation_rms=float(delta),weight_norm=float(m.input_proj.weight[:,c.shape[1]-1].norm()))
def grow_study(d,t,delta):
    """Matched 20/40-step old/new/unchanged sensitivity. Never used for a policy decision."""
    with isolated():
        m,o,_=source_state(d,t);q,ids=banks(d,t);x,y,z=[q[r]for r in ('warm','eval','audit')]
        model=SOMA.unpack(m.pack()).to(d.dev)
        items,_=evidence(model,x,st.make_obs(d).proj)
        prop=next(a for a in items if a['op']=='grow')
        before=energy(model,y,d,t,'J-eval');rows=[]
        base=length(m)
        for name in ['null','legacy','improved']:
            if name=='null':a,b=copy_pair(m,o)
            else:a,b,_=child(m,o,prop,d.name,t,legacy=name=='legacy')
            cost=penalty(base,length(a))
            tr=Train(a,b,device=d.dev)
            for n in (20,40):
                warm(tr,x,d,t,n-20,n)
                rows.append(dict(arm=name,n=n,J=energy(tr.m,y,d,t,'J-eval'),audit=energy(tr.m,z,d,t,'J-audit'),cost=cost,
                    **(measure_usage(tr.m,z) if name!='null'else {})))
        for v in rows:
            null=next(b for b in rows if b['arm']=='null' and b['n']==v['n'])
            v.update(net=min(before,null['J'])-v['J']-v['cost'],audit_net=null['audit']-v['audit']-v['cost'])
            v.update(passed=v['net']>delta)
        return dict(t=t,records=rows,updates=120,reference=before,banks=ids)

