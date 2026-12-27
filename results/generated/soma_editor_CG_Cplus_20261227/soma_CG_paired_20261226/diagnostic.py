"""First EMA request: matched independent fork comparisons. No tasks are accessed until paths are sealed."""
from shared import *
from collections import defaultdict
def pick_alternatives(rec,source):
    alternatives={}
    for kind in P['ops']:
        candidates=[v for v in rec['proposals']['valid']if v['op']==kind and
                    v['id']!=rec['candidates'][kind]['proposal']['id']]
        if not candidates:continue
        assert kind!='grow'
        rng=random.Random(c.seed_for('independent-intratype-v1',source,rec['request'],kind))
        alternatives['alt_'+kind]=rng.choice(sorted(candidates,key=six.identity))
    return alternatives
def save_probe_model(path,tr):
    # Persist full inference snapshots; do not downcast learned parameters.
    p=tr.m.pack()
    p['model']={k:z.detach().cpu()for k,z in p['model'].items()}
    c.checkpoint(path,p)
    return sha(path)
def persist_arm(tmp,k,tr):
    c.checkpoint(tmp/('fork_'+k+'.pt'),c.freeze(tr))
def extend(d,tmp,folder,rec,notify):
    if rec is None:return dict(status='no_request',branches={},updates=0,seconds=0.)
    t=rec['request'];u=t+100
    began=time.time()
    parent=c.thaw(c.fileload(tmp/'fork_parent.pt'),'cpu')
    m,o=parent.snapshot()
    assert six.digest_state(m,o)==rec['parent']
    assert t==parent.steps
    variants=pick_alternatives(rec,d.name)
    keys=['null',*rec['candidates'],*variants]
    warm,ids=d.role('warm',t,256)
    home=folder/'forks';home.mkdir(exist_ok=True)
    out=dict(status='sealed',request=t,at=u,parent=rec['parent'],nominees=rec['nominees'],decisions=rec['decision'],
             alternatives=variants,branches={},warm=c.digest(list(ids)),updates=0)
    n=0;tot=(len(keys)-len(variants))*200+len(variants)*320
    orders={}
    for k in keys:
        notify('fork',n,tot,arm=k)
        if k in variants:
            a,b=six.make_child(m,o,variants[k],d.name,t)
            tr=six.warm(c.Train(a,b,d.dev),warm.to(d.dev),d,t)
            start=t+1
            n+=20
        else:
            tr=c.thaw(c.fileload(tmp/('fork_'+k+'.pt')),d.dev)
            assert tr.steps==u+20
            start=u+1
        files={}
        if start>u:files['100']=save_probe_model(home/f'{k}_100.pt',tr)
        for step in range(start,t+301):
            x,h=d.online(step)
            if step in orders:assert h==orders[step]
            else:orders[step]=h
            values=tr.update(x.to(d.dev),d.name,step);n+=1
            if not torch.isfinite(values).all():raise FloatingPointError(k)
            dt=step-t
            if dt in P['diagnostic_offsets']:
                files[str(dt)]=save_probe_model(home/f'{k}_{dt}.pt',tr)
                notify('fork',n,tot,arm=k)
        assert tr.steps==t+320
        assert set(files)==set(map(str,P['diagnostic_offsets']))
        out['branches'][k]=dict(files=files,updates=320 if k in variants else 200,final=op4.length(tr.snapshot()[0]))
        del tr
    assert n==tot and len(orders)>=200 and all(d.online(step)[1]==h for step,h in orders.items())
    out.update(updates=n,order=c.digest(orders),seconds=time.time()-began)
    return out

def diagnostic_probe(d,standard):
    from readout4 import Probe
    if d.ds!='controlled':return standard,'shared_development_probes'
    class NewInputs:
        ds='controlled'
        defs=d.defs
        dev=d.dev
        def phase(self,t):return d.phase(t)
        def probe(self,j):
            data={}
            for role,n in c.C['probe_roles'].items():
                z=d.gen.role(d.seed,'CG-fork-only:'+role+(':branch'if j==3 else ''),min(j,2),n,branch_only=j==3)
                y=z['labels'].copy()
                if j==3:y[:,2]-=1
                data[role]=dict(x=torch.from_numpy(z['x']),labels=y,ids=z['ids'])
            return data
    probe=Probe(NewInputs())
    def allids(h):return {k for p in h.pools.values()for r in c.st.ROLES for k in p[r]['ids']}
    assert allids(probe).isdisjoint(allids(standard))
    return probe,'independent_development_probes'
def score_forks(d,folder,record,standard,notify):
    if not record['branches']:return dict(status='no_request',by_arm={})
    probe,pool=diagnostic_probe(d,standard)
    fixed=[k for k,j,col,n in d.defs if j<=d.phase(record['at'])]
    out={}
    total=len(record['branches'])*len(P['diagnostic_offsets']);count=0
    for k,info in record['branches'].items():
        items=[]
        for offset in P['diagnostic_offsets']:
            path=folder/'forks'/f'{k}_{offset}.pt'
            assert sha(path)==info['files'][str(offset)]
            t=record['request']+offset
            # Stage passed to scorer is fixed at the decision, so a later arriving task never enters.
            res=probe.score(c.fileload(path),record['at'])
            assert set(res['tasks'])==set(fixed)
            items.append(dict(step=t,offset=offset,tasks=res['tasks'],model=res['model'],
                             ba=sum(res['tasks'].values())/len(fixed)))
            count+=1
            notify('fork_probe',count,total,arm=k)
        out[k]=dict(measurements=items,ba=sum(x['ba']for x in items)/len(items))
    for k,row in out.items():
        row['gain']=row['ba']-out['null']['ba']
        row['task_gain']={a:sum(x['tasks'][a]-z['tasks'][a] for x,z in zip(row['measurements'],out['null']['measurements']))/len(row['measurements'])for a in fixed}
        if k.startswith('alt_'):row['default_minus_alt']=out[k[4:]]['ba']-row['ba']
    if probe is not standard:c.save(folder/'fork_head_audit.json',dict(pools=probe.poolhash,heads=probe.info))
    return dict(status='scored',by_arm=out,pool=pool,tasks=fixed,request=record['request'],decision_at=record['at'],
                decisions=record['decisions'],nominees=record['nominees'],updates=record['updates'])
