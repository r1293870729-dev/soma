"""Build the matched arms without task access, seal their actions, then fit probes."""
from parents import *
from capacity import Head,fit,decide,vectors,grab
from assess import head
from pathlib import Path
from statistics import fmean
import itertools,collections
def settings():
    files=[HERE/f for f in ('spec.json','parents.py','capacity.py','trial.py')]+[P/'engine.py', B/'configs/frozen.json',B/'audit_selected.py',B/'core/registry.json']
    return {str(p.relative_to(HERE.parent)):sha(p) for p in files}
def prepare():
    eg.check_headers()
    stamp=HERE/'locked.json'
    new=settings()
    if not stamp.exists():common.save(stamp,new)
    assert json.loads(stamp.read_text())==new
    return sha(stamp)
def paths(f,s):
    out=HERE/'estimated'/f'{f}_{s}'
    out.mkdir(parents=True,exist_ok=True)
    return out
def pair(f,s,stamp):
    out=paths(f,s)
    if (out/'decisions.json').exists():
        assert common.read(out/'decisions.json')['stamp']==stamp
        return
    parent=folder(f,s)
    info=common.read(parent/'manifest.json')
    assert info['code']==sha(HERE/'parents.py') and sha(parent/'trace.json')==info['trace']
    rows=common.read(parent/'trace.json')
    assert len(rows)==3000 and all(x['dc']==4 for x in rows)
    d=stream(f,s);cache={};raw={};cards={};measures=[]
    for delay,a in itertools.product(delays,arms):
        events=info['schedule'][str(delay)]
        assert len(set(len(v) for v in events.values()))==1
        times=events[a]
        want=[q[0] for q in eg.decisions(rows,'up',delay)] if a=='ema_R' else sched(len(times),a,s,f)
        assert times==want
        previous=Head('base',0)
        flat=Head('base',0)
        for j,t in enumerate(times):
            if t not in cache:
                m=get_model(f,s,t)
                warm,sel,val=grab(d,m,t)
                candidates=fit(m,warm)
                cache[t]=(candidates,sel,val)
            candidates,sel,val=cache[t]
            prev=previous
            previous,log=decide(previous,candidates,sel,val)
            flat,flog=decide(flat,candidates,sel,val,0)
            key=f'{delay}_{a}_{t}'
            assert all(torch.isfinite(c.loss(val)).all() for c in (previous,flat))
            raw[key]=dict(main=previous.pack(),reuse=flat.pack())
            log.update(arm=a,delay=delay,step=t,request=j+1,final_kind=previous.kind,
                       reuse_kind=flat.kind,reuse_change=flog['accepted'],reuse_audit=flog,
                       selected_cost=previous.cost())
            cards[key]=log
            # Dedicated data that neither chose the rank nor passed the gate.
            block=d.gen.role(s,'post-decision-independent:'+str(t),d.phase(t),512)
            x=torch.from_numpy(block['x'])
            m=get_model(f,s,t)
            h,z,pred=vectors(m,x)
            def mse(hd):
                return float((hd.decode(pred,hd.code(h,z))-x.double()).square().mean())
            measures.append(dict(arm=a,delay=delay,t=t,before=mse(prev),deployed=mse(previous),refit_only=mse(flat),unmodified=mse(candidates[0])))
    common.checkpoint(out/'edits.pt',raw)
    common.save(out/'decisions.json',dict(stamp=stamp,info_hash=sha(parent/'manifest.json'),choices=cards,measures=measures,head_hash=sha(out/'edits.pt')))
def readheads(f,s,stamp):
    p=paths(f,s);data=common.read(p/'decisions.json')
    info=folder(f,s)/'manifest.json'
    assert data['stamp']==stamp and sha(info)==data['info_hash'] and data['head_hash']==sha(p/'edits.pt')
    raw=torch.load(p/'edits.pt',map_location='cpu',weights_only=True)
    return common.read(info),data,raw
def active(raw,agenda,delay,arm,t,mode='main'):
    if arm=='base':return Head('base',0)
    opts=[v for v in agenda[str(delay)][arm] if v<=t]
    return Head(**raw[f'{delay}_{arm}_{max(opts)}'][mode]) if opts else Head('base',0)
def features(m,x):
    return tuple(torch.cat(z) for z in zip(*(vectors(m,xx) for xx in x.split(64))))
def score(f,s,stamp):
    out=paths(f,s)
    if (out/'scores.json').exists():
        assert common.read(out/'scores.json')['stamp']==stamp
        return
    info,log,raw=readheads(f,s,stamp)
    d=stream(f,s);ag=info['schedule']
    bags={j:d.probe(j) for j in range(4)}
    ids={r:set(i for b in bags.values() for i in b[r]['ids']) for r in st.ROLES}
    assert all(len(v)==4*st.C['probe_roles'][k] for k,v in ids.items())
    assert all(not ids[u]&ids[v] for u,v in itertools.combinations(st.ROLES,2))
    vals={j:d.valid(j) for j in range(3)}
    records=[];total=0
    jobs=[(3000,None,None)]+[(tau-1+lag,j+1,lag) for j,tau in enumerate(info['edges']) for lag in (100,200)]
    for t,stage,lag in jobs:
        m=get_model(f,s,t);state=digest(m.pack())
        assert t!=3000 or state==info['end']
        use=[q for q in d.defs if stage is None or q[1]==stage]
        indices={3 if key=='S3_branch' else j for key,j,col,n in use}
        views={i:{r:features(m,bags[i][r]['x']) for r in st.ROLES} for i in sorted(indices)}
        evaldata={j:(features(m,x),x.double()) for j,x in vals.items() if stage is None or j==stage}
        base=Head('base',0)
        def loss(hd):
            return fmean(float((hd.decode(p,hd.code(h,z))-x).square().mean()) for (h,z,p),x in evaldata.values())
        memo={}
        for delay,a in [(-1,'base')]+list(itertools.product(delays,arms)):
            e=active(raw,ag,delay,a,t)
            flat=active(raw,ag,delay,a,t,'reuse')
            key=digest([e.W,e.offset]) if e.rank else 'base'
            if key not in memo:
                result={}
                for name,j,col,n in use:
                    i=3 if name=='S3_branch' else j
                    feat={role:e.code(*views[i][role][:2]) for role in st.ROLES}
                    item=head(feat,bags[i],col,n)
                    result[name]=item['BA']
                    total+=1
                memo[key]=result
            records.append(dict(delay=delay,arm=a,t=t,stage=stage+1 if stage is not None else 'terminal',
                           lag=lag,tasks=memo[key],mean_BA=fmean(memo[key].values()),rank=e.rank,
                           kind=e.kind,mean_MSE=loss(e),reuse_MSE=loss(flat),untouched_MSE=loss(base)))
        assert state==digest(m.pack())
    common.save(out/'scores.json',dict(stamp=stamp,seed=s,source=f,all_results=records,
               fitted=total,decisions=sha(out/'decisions.json'),probe_ids={k:digest(sorted(v)) for k,v in ids.items()}))
def run(kind):
    stamp=prepare()
    for s in seeds:
        for f in gens:
            if not (folder(f,s)/'manifest.json').is_file():
                if kind=='available':continue
                if kind=='wait':
                    begin=time.monotonic()
                    while not (folder(f,s)/'manifest.json').is_file():
                        if time.monotonic()-begin>240:raise TimeoutError('parent not ready')
                        time.sleep(4)
                else:raise RuntimeError('missing parent')
            start=time.monotonic()
            pair(f,s,stamp)
            score(f,s,stamp)
            print(time.strftime('%H:%M:%S'),f,s,'completed',round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'all')
