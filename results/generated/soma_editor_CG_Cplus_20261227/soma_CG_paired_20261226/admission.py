"""Blinded nomination and confirmation. No evaluation labels or switch times."""
import itertools,statistics
from shared import *
from statistics import fmean as mean
from six import linear_features,parts,checked8,veto6,rule
METRICS=('repr','cons','retain')
def avg(z):return mean(float(x) for x in z)
def stats(z):
    assert len(z)==8 and all(math.isfinite(x) for x in z)
    return dict(delta=mean(z),se=statistics.stdev(z)/math.sqrt(len(z)),blocks=z)
def evidence_scores(g,cal):
    # Common dimensionless units, limited influence of one very noisy metric.
    scale={k:max(cal['scale'][k],g[k]['se'],1e-12) for k in g}
    raw={k:g[k]['delta']/scale[k] for k in g}
    score=mean(math.tanh(raw[k]) for k in METRICS)
    return score,raw,scale

def gain(g,cal,cost):
    q,z,sc=evidence_scores(g,cal)
    # Apply signed P3 only in the final composite. A cheaper structure alone cannot pass.
    net=q-cost/sc['J']
    checks=dict(quality=q>0 and net>cal['cut'],fit=z['J']>=-1,
                retain=z['retain']>=-1,repr=z['repr']>=-1)
    return dict(score=q,net=net,scales=sc,z=z,checks=checks,passes=all(checks.values()))
def consistency(a,b):
    # Dimensionless ratio. Denominator protects against degenerate constant embeddings.
    contrast=[]
    for x,y in zip(a.split(32),b.split(32)):
        var=(x-x.mean(0)).square().sum()
        if float(var)<=1e-12:raise ArithmeticError('collapsed features')
        contrast.append(float((x-y).square().sum()/var))
    return contrast
def geometry(a,ref):
    out=[]
    for z,r in zip(a.split(16),ref.split(16)):
        x=z-z.mean(0); y=r-r.mean(0)
        den=(x.T@x).norm()*(y.T@y).norm()
        if float(den)<1e-12:raise ArithmeticError('collapsed historic features')
        out.append(float((x.T@y).square().sum()/den))
    return out

def anchor(d,tr):
    x,ids=d.anchor()
    assert len(set(ids))==256
    return x,ids,torch.from_numpy(veto6.embed(tr.m,x,d.dev))
def compare_banks(d,arms,u,hold,rank=False):
    # Two disjoint role sets. Both come from the stream distribution at u.
    x,ids=d.role('audit' if rank else 'future',u,256)
    y,yids=(x,ids) if rank else d.role('eval',u,256)
    ix=slice(0,128) if rank else slice(128,256)
    past,pids,p0=hold
    xs=past[ix]
    clean=linear_features(arms,x,d.dev)
    # Label-free local sensitivity to a small isotropic perturbation. No assumed class invariance.
    scale=x.flatten(1).var(0,unbiased=False).mean().sqrt()*P['cons_noise']
    eps=torch.randn(x.shape,generator=torch.Generator().manual_seed(c.seed_for('jitter',d.name,u,rank)))
    jitter=linear_features(arms,x+eps*scale,d.dev)
    old=linear_features(arms,xs,d.dev)
    jstats={k:parts(a.m,y.to(d.dev),d.name,u) for k,a in arms.items()}
    cons={k:consistency(torch.from_numpy(clean[k]),torch.from_numpy(jitter[k])) for k in arms}
    keep={k:geometry(torch.from_numpy(old[k]),p0[ix]) for k in arms}
    gains={}
    target=x.double().flatten(1).numpy()
    def diff(b,a):return stats([v-w for v,w in zip(b,a)])
    for k in arms:
        if k=='null':continue
        # Use the numerically verified paired augmented-system QR solver directly.
        e,b=checked8.alternative(clean[k],clean['null'],target)
        gains[k]=dict(repr=diff(b.tolist(),e.tolist()),cons=diff(cons['null'],cons[k]),
             retain=diff(keep[k],keep['null']),J=diff(jstats['null']['blocks'],jstats[k]['blocks']))
    return gains,jstats,list(ids)+([] if rank else list(yids))+list(pids[ix])
def policy(ranking,final,cal,rec):
    rank={k:gain(g,cal,0.) for k,g in ranking.items()}
    first=max(ranking,key=lambda k:ranking[k]['repr']['delta']-ranking[k]['repr']['se'],default=None)
    viable=[k for k,v in rank.items() if v['passes']]
    # Explicit screening before opening independent confirmation banks.
    second=max(viable,key=lambda k:rank[k]['score'],default=None)
    if final is None:return first,second,rank
    assert set(final)==set(ranking)==set(rec['candidates'])
    for k,g in final.items():
        r=rec['candidates'][k]
        old=rule(g['repr'],dict(gain=g['J']['delta'],se=g['J']['se']),r['cost'])
        fresh=gain(g,cal,r['cost'])
        r.update(preview=rank[k],nomination=ranking[k],confirm=g,legacy=old,revised=fresh)
    return dict(legacy=first if first and rec['candidates'][first]['legacy']['passes'] else 'null',
                revised=second if second and rec['candidates'][second]['revised']['passes'] else 'null')

def finish(d,tx,u,hold,cal):
    assert u==tx.t+100 and len({a.steps for a in tx.arms.values()})==1
    rec=tx.record
    ranking,_,a=compare_banks(d,tx.arms,u,hold,True)
    first,second,_=policy(ranking,None,cal,rec)
    rec['nominees']=dict(legacy=first,revised=second)
    final,j,b=compare_banks(d,tx.arms,u,hold,False)
    ids=tx.warm_ids+a+b
    assert len(set(ids))==len(ids)==1280
    rec['decision']=policy(ranking,final,cal,rec)
    assert (first,second)==policy(ranking,None,cal,rec)[:2]
    rec.update(confirmed_at=u,bank_ids=c.digest(ids),losses=j,updates=len(tx.arms)*120)
    for k,tr in tx.arms.items():
        m,o=tr.snapshot();op4.registry(m,o)
        if k!='null':assert op4.length(m)['L']==rec['candidates'][k]['after']['L']
    return rec

def calibrate_noise(pairs):
    # 8 paired blocks per snapshot. Enumeration estimates a local noise scale, not a test.
    signs=list(itertools.product((-1,1),repeat=8))
    pool=[]
    for pair in pairs:
        for s in signs:
            pool.append({k:stats([x*y for x,y in zip(z['blocks'],s)]) for k,z in pair.items()})
    q=stream.G.qtile
    sc={k:max(1e-12,q([abs(z[k]['delta']) for z in pool],1-P['alpha'])) for k in pairs[0]}
    v=[evidence_scores(g,dict(scale=sc))[0] for g in pool]
    return dict(scale=sc,cut=max(0.,q(v,1-P['alpha'])),draws=len(v))
def calibrate(d,arch,folder,notify):
    assert d.fit and d.case=='stable'
    tr,obs=new_parent(d,arch)
    rows=[];pairs=[];signals=[]
    for t in range(1,801):
        rows.append(stream.step(d,tr,obs,t))
        if t%50==0:notify('calibration',t,800)
        if t==500:hold=anchor(d,tr)
        if t in P['cal_requests']:
            x,ids=d.role('warm',t,256);x=x.to(d.dev)
            arms={}
            for k in ['null','repeat']:
                a=c.training_clone(tr)
                # Change the independent warm bootstrap only. Same warm noise and online future.
                with six.ed.isolated():
                    c.C['optimizer']['lr']=.00025
                    for i in range(20):
                        idx=six.ed.orderrows(d,t,i if k=='null' else i+20)
                        v=a.update(x.index_select(0,torch.as_tensor(idx,device=d.dev)),d.name,i,'match-'+str(t))
                        assert torch.isfinite(v).all()
                arms[k]=a
            for u in range(t+1,t+101):
                batch,_=d.online(u)
                for a in arms.values():assert torch.isfinite(a.update(batch.to(d.dev),d.name,u)).all()
            diffs,_,used=compare_banks(d,arms,u,hold)
            assert len(set(used+ids))==len(used+ids)
            pairs.append(diffs['repeat'])
    result=calibrate_noise(pairs)
    result.update(seed=d.seed,source=d.fam,model=arch,pairs=pairs,
         updates=1520,stable_clock_steps=len(rows),first_state=c.state(tr))
    write(folder/'calibration.json',result)
    return result
