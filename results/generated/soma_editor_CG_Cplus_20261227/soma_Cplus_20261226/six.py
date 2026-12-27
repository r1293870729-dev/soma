"""Six operations for the frozen wait-50 SOMA protocol. No task outcomes here."""
import copy
import math
import os
import sys
from pathlib import Path
from statistics import fmean
from itertools import combinations
from dataclasses import dataclass

HERE = Path(__file__).resolve().parent
BASE = HERE
os.environ.setdefault("KMP_USE_SHM","0")
sys.dont_write_bytecode = True
sys.path.insert(0, str(BASE))
import streams_new as stream
from streams_new import c, torch
import inspection as ed
import operators4 as op4
import topology
import editor5
import veto6
import checked8

OPS = ('grow', 'split', 'merge', 'prune', 'add', 'remove')
WAIT, WARM, FOLLOW = 50, 20, 100
BATCH = 256
LEGACY = ('grow','split','merge','prune')


def verify_base():
    if not __debug__:
        raise RuntimeError("Assertions required for the frozen engine")
    if stream.ROOT != BASE:
        raise RuntimeError("Unexpected SOMA import")
    lock = c.sha(BASE/"plan.json")
    assert c.C['model']['beta_kl'] == 1 and op4.RULE['lam'] == .00016
    assert op4.RULE['reference_N'] == 2048 and c.C['optimizer']['lr'] == .001
    return lock


def identity(q):
    return (OPS.index(q['op']), tuple(int(v) for v in q['id'].split('.')))


def edge(m, i, j, kind):
    if kind not in ('add','remove') or not 0 <= i < j < len(m.nids):
        raise ValueError('invalid edge or self loop')
    if bool(m.A[i,j]) != (kind=='remove'):
        raise ValueError('duplicate or missing edge')
    a=m.A.clone()
    a[i,j]=a[j,i]=int(kind=='add')
    if not topology.connected(a):
        raise ValueError('bridge')
    if a.sum(1).max()>c.C['model']['max_degree']:
        raise ValueError('degree')
    return dict(op=kind, id=f'{m.nids[i]}.{m.nids[j]}', left=i, right=j)


def make_child(m,o,q,pair,t):
    """CPU snapshot transform. All optimizer slots belong to the returned branch."""
    op4.registry(m,o)
    k=q['op']
    if k in LEGACY:
        a,b,_=op4.child(m,o,q,pair,t)
        if k=='split':
            assert torch.nonzero(a.A[-1]).flatten().tolist()==[q['index']]
    elif k in ('add','remove'):
        base=edge(m,q['left'],q['right'],k)
        if q['id']!=base['id']:
            raise ValueError('stale edge ids')
        a,b=topology.change(m,o,base,pair,t,'T3')
        a.nids,a.cids=list(a.nids),list(a.cids)
        assert not a.A.data_ptr()==m.A.data_ptr()
        assert (m.A!=a.A).sum()==2
        assert c.digest(b.pack())==c.digest(o.pack())
        for n,p in m.named_parameters():
            v=dict(a.named_parameters())[n]
            assert torch.equal(v,p) and v.data_ptr()!=p.data_ptr()
    else:
        raise ValueError(k)
    op4.registry(a,b)
    return a,b


def four_node_fixture(m,o,pair,t):
    """Fixed topology positive control. Never counted as a signal-initiated change."""
    if m.nids!=[0,1] or m.next_nid!=2:
        raise ValueError('Need frozen two-node topology')
    for i in (0,1):
        m,o=make_child(m,o,dict(op='split',index=i,id=str(m.nids[i])),pair,t)
    # 0--1, 0--2, 1--3 + 1--2. Edge 1--3 must never be removed.
    return make_child(m,o,edge(m,1,2,'add'),pair,t)


def proposals(m, x, proj):
    """One *within-type* best warm proposal. Never rank unlike raw evidence across types."""
    raw,invalid=op4.evidence(m,x,proj)
    # Compute the small K-column cosine matrix in CPU float64 for either backend.
    with torch.no_grad():
        w=m.responsibilities(m.encode(x)[0]).cpu().double()
        norm=w.norm(dim=0)
        unit=w/norm.clamp_min(1e-12)
        sim=(unit.T@unit).clamp(0.,1.)
    for i,j in combinations(range(len(m.nids)),2):
        kind='remove' if m.A[i,j] else 'add'
        try:
            p=edge(m,i,j,kind)
        except ValueError as e:
            invalid.append([kind,f'{m.nids[i]}.{m.nids[j]}',str(e)])
            continue
        if min(float(norm[i]),float(norm[j]))<=1e-12:
            invalid.append([kind,p['id'],'insufficient-responsibility'])
            continue
        cosine=float(sim[i,j])
        raw.append(dict(p,evidence=cosine if kind=='add' else 1-cosine,cosine=cosine))
    best={}
    for q in sorted(raw,key=identity):
        if not math.isfinite(q['evidence']):
            raise FloatingPointError('evidence')
        if q['op'] not in best or q['evidence']>best[q['op']]['evidence']:
            best[q['op']]=q
    return best,dict(valid=[ed.compact(z)for z in raw],invalid=invalid,
                     unavailable=[op for op in OPS if op not in best])


def warm(tr, x, d, t):
    # Optimizer age includes *all* previous warm steps. The data clock does not.
    start=tr.steps
    with ed.isolated():
        c.C['optimizer']['lr']=.00025
        for j in range(WARM):
            rows=torch.as_tensor(ed.orderrows(d,t,j),device=d.dev)
            val=tr.update(x.index_select(0,rows),d.name,j,'match-'+str(t))
            if not torch.isfinite(val).all():
                raise FloatingPointError('nonfinite warm')
    assert tr.steps==start+WARM
    return tr


def digest_state(m,o):
    return c.digest([m.pack(),o.pack()])


@dataclass
class Trial:
    t:int
    origin:str
    arms:dict
    record:dict
    warm_ids:list


def begin(d,t,parent,enabled=OPS):
    """Only a warm bank at t is available to the proposer."""
    if not enabled or not set(enabled)<=set(OPS):
        raise ValueError('empty or unknown candidate set')
    m,o=parent.snapshot()
    op4.registry(m,o)
    origin=digest_state(m,o)
    x,ids=d.role('warm',t,BATCH)
    assert len(set(ids))==BATCH
    with ed.isolated():
        # Archived paired_new.perform computes the grow direction on the CPU.
        # Use it for all six initializations, then train the branches on d.dev.
        tmp=c.SOMA.unpack(m.pack())
        choices,proof=proposals(tmp,x.cpu(),c.st.make_obs(d).proj)
        del tmp
        x=x.to(d.dev)
        before=op4.length(m)
        null=c.Train(*c.copy_pair(m,o),device=d.dev)
        arms={'null':warm(null,x,d,t)}
        rec=dict(request=t,prior_warm=parent.steps-t,before=before,proposals=proof,
                 budget=list(enabled),parent=origin,device=str(d.dev),candidates={})
        for kind in OPS:
            if kind not in enabled or kind not in choices:
                continue
            q=choices[kind]
            a,b=make_child(m,o,q,d.name,t)
            after=op4.length(a)
            rec['candidates'][kind]=dict(proposal=ed.compact(q),after=after,
                 cost=op4.penalty(before,after),initial=digest_state(a,b))
            arms[kind]=warm(c.Train(a,b,d.dev),x,d,t)
            rec['candidates'][kind]['warm_state']=c.state(arms[kind])
        assert digest_state(m,o)==origin
    assert len({r.steps for r in arms.values()})==1
    return Trial(t,origin,arms,rec,ids)


def step_arms(trial,x,name,u):
    """The active path remains the equal-warm null up to and including decision time."""
    expected=u-1+trial.record['prior_warm']+WARM
    assert trial.t<u<=trial.t+FOLLOW
    for op,a in trial.arms.items():
        assert a.steps==expected
        y=a.update(x,name,u)
        if not torch.isfinite(y).all():
            raise FloatingPointError(op)
        if op=='null':
            active=y.cpu().tolist()
    return active,trial.arms['null'].residual.cpu()


def linear_features(arms,x,dev):
    return {k:veto6.embed(v.m,x,dev) for k,v in arms.items()}


def compare(features,target):
    y=target.flatten(1).double().numpy()
    return {k:checked8.checked(v,features['null'],y)
            for k,v in features.items() if k!='null'}


@torch.no_grad()
def parts(m,x,name,t):
    # Preserve the 8 paired blocks and the antithetic noise of editor5.examine.
    eps=c.noise(m,name,'v5-eval',t,len(x)).to(x.device)
    j=[]; acc={key:[] for key in ('rec','mse','kl','sep','use')}
    for a,b in zip(x.split(32),eps.split(32)):
        v1,r1,_=c.objective(m,a,b,history=None)
        v2,r2,_=c.objective(m,a,-b,history=None)
        j.append((float(v1)+float(v2))/2)
        for k in acc:
            acc[k].append((float(r1[k])+float(r2[k]))/2)
    assert len(j)==8 and all(math.isfinite(z) for z in j)
    return dict(blocks=j,J=fmean(j),**{k:fmean(v) for k,v in acc.items()})


def rule(rep,j,cost):
    rep_margin=rep['delta']-rep['se']
    fit_margin=j['gain']-cost+j['se']
    if not all(math.isfinite(t) for t in (cost,rep_margin,fit_margin)):
        raise FloatingPointError('nonfinite decision')
    return dict(rep_margin=rep_margin, fit_margin=fit_margin,
                rep_pass=rep_margin>0, fit_pass=fit_margin>=0,
                passes=rep_margin>0 and fit_margin>=0)


