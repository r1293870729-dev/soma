"""One paired experiment, resumable at the group boundary. Python assertions required."""
import tempfile,sys,gc,fcntl
from admission import *
GATES=('legacy','revised')
CLOCKS=('ema','periodic','random')
def lock_state():
    return dict(core=core_hash(),files=pin([ROOT/x for x in ('worker.py','admission.py','protocol.md')]))
def matches(e,n,f,s):
    # Blind post-hoc comparators. Exclude pairs with overlapping trial windows.
    p,r=stream.G.matches(e,n,f,s)
    if n==2 and min(p[1]-p[0],r[1]-r[0])<=100:
        slots=stream.G.A['slots']
        legal=[(a,b)for a in e for b in e if stream.G.block(a)==0 and stream.G.block(b)==1 and b-a>100]
        if p[1]-p[0]<=100:
            p=list(min(legal,key=lambda q:sum(abs(t-mean(lim)) for t,lim in zip(q,slots))))
        if r[1]-r[0]<=100:
            r=list(random.Random(c.seed_for('legal-match',f,s)).choice(legal))
    assert all(len(z)==n and set(z)<=set(e)and(n<2 or z[1]-z[0]>100) for z in (p,r))
    return dict(periodic=p,random=r)
def get_cal(f,arch,notify):
    folder=ROOT/'calibration'/f/arch;folder.mkdir(parents=True,exist_ok=True)
    path=folder/'calibration.json'
    with (folder/'cal.lock').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX)
        if path.exists():cal=read(path)
        else:cal=calibrate(Source(f,P['seed_fit']),arch,folder,notify)
        assert cal['seed']==P['seed_fit']and cal['model']==arch and cal['source']==f
        assert 0<=cal['cut']<=1 and min(cal['scale'].values())>0
        return cal
def marklist(d):
    return {t+h-1 for t in d.edges for h in P['horizons']}|{3000}
def clock(rows,ref,f,s):
    # R follows the actual deployed path. The gradient grid is shared and causal.
    return stream.online([dict(t=z['t'],g=a['g'],R=z['R']) for z,a in zip(rows,ref)],f,s)
def branch(d,folder,tmp,cal,base,snap,marks,hold,notify,name,gate,requests,plain=None):
    parent=plain is None
    adaptive=name.endswith('_ema')
    first=601 if parent else requests[0]
    start=600 if parent else max(600,((first-1)//300)*300)
    tr,obs=restore(d,snap if start==600 else tmp/f'jump{start}.pt')
    assert tr.steps==start
    if start==600:assert c.state(tr)==base['state']
    ref=base['rows']if parent else plain['rows']
    rows=ref[:start]
    points={} if parent else {t:p for t,p in plain['points'].items() if t<=start}
    tx=None;logs=[];times=[];probe_steps=marklist(d);tic=time.time()
    notify(name,start,3000)
    for t in range(start+1,3001):
        if tx is None:
            row=stream.step(d,tr,obs,t)
        else:
            x,h=d.online(t)
            vals,res=six.step_arms(tx,x.to(d.dev),d.name,t)
            now=obs.update(res)
            row=dict(t=t,R=now['ema_R'],g=vals[1],mse=vals[2],J=vals[0],order=h)
            if t==tx.t+100:
                note=finish(d,tx,t,hold,cal)
                tr=tx.arms[note['decision'][gate]]
                logs.append(note)
                tx=None
        rows.append(row)
        if not parent:assert row['order']==ref[t-1]['order']
        if parent and t%300==0 and t<=2400:save_state(tmp/f'jump{t}.pt',tr,obs)
        # At t the deployed model is the just-updated (or confirmed) model, prior to new warm-up.
        if t in probe_steps:
            path=tmp/f'{name}_{t}.pt' if t<3000 else folder/(name+'.pt')
            c.checkpoint(path,tr.m.pack());points[t]=path
        due=False
        if not parent and first<=t<=2600 and t%10==0:
            if adaptive:
                q=clock(rows,ref,d.fam,d.seed)['requests']['ema50']
                assert times==[a for a in q if a<t]
                due=t in q
            else:due=t in requests
        if due:
            assert tx is None
            if not times:assert t==first
            times.append(t)
            notify(name,t,3000,request=t,attempt=len(times))
            tx=six.begin(d,t,tr);tr=tx.arms['null']
        if t%50==0: notify(name,t,3000,attempt=len(times),decisions=[v['decision'][gate] for v in logs])
    assert tx is None and len(rows)==3000 and set(points)==probe_steps
    assert tr.steps==3000+20*len(times) and len(logs)==len(times)
    details=clock(rows,rows if parent else ref,d.fam,d.seed)
    if not parent:assert times==(details['requests']['ema50']if adaptive else requests)
    assert all(math.isfinite(z[k]) for z in rows for k in ('J','mse','g'))
    assert all(z['R'] is None if z['t']<=20 else math.isfinite(z['R']) for z in rows)
    info=op4.length(tr.snapshot()[0])
    write(folder/(name+'.json'),dict(rows=rows,events=logs,requests=times,clock=details,structure=info))
    print('locked path',d.name,d.case,name,times,[r['decision'][gate]for r in logs],round(time.time()-tic,1),flush=True)
    return dict(rows=rows,events=logs,requests=times,points=points,clock=details,structure=info,
                run=name,seconds=time.time()-tic,model_sha=sha(points[3000]))
def equivalent(x,gate):
    return all(v['decision'][gate]==v['decision']['legacy']for v in x['events'])
def setup(f,s,case,arch,folder,tmp,notify):
    cal=get_cal(f,arch,notify)
    gc.collect()
    d=Source(f,s);d.case=case
    meta=read(folder.parent/'prefix600.json');snap=folder.parent/'prefix600.pt'
    assert meta['core']==core_hash()and meta['sha']==sha(snap)and meta['device']==d.dev
    assert min(d.edges)>600 and max(marklist(d))==3000
    for a in P['families']:
        check=key(f,s,a)/'prefix128.json'
        if check.exists():assert read(check)['common']==meta['common']
    tr,ob=restore(d,snap);hold=anchor(d,tr);del tr,ob
    mark=marklist(d);assert len(mark)==23
    def run(*args):return branch(d,folder,tmp,cal,meta,snap,mark,hold,notify,*args)
    plain=run('plain',None,[])
    paths={'plain':plain};cache={}
    eligible=plain['clock']['eligible']
    first=plain['clock']['requests']['ema50'][:1]
    for gate in GATES:
        for clockname in CLOCKS:
            name=gate+'_'+clockname
            target=first if clockname=='ema'else controls[clockname]
            same=(clockname=='ema',tuple(target))
            # Only alias trajectories when the blinded decisions at every actual request agree.
            if not target:x=plain
            elif same in cache and equivalent(cache[same],gate) and cache[same]['run'].startswith('legacy'):
                x=cache[same]
            elif same in cache and cache[same]['run'].startswith(gate):
                x=cache[same]
            else:
                x=run(name,gate,target,plain);cache[same]=x
            paths[name]=x
            if clockname=='ema':
                controls=matches(eligible,len(x['requests']),f,s)
            else:assert x['requests']==controls[clockname]
        assert len({len(paths[gate+'_'+k]['requests'])for k in CLOCKS})==1
    # No task head, task labels or BA are used by any decision. Save immutable evidence before scoring.
    frozen={k:dict(path=v['run'],sha=sha(folder/(v['run']+'.json')),model=v['model_sha'])for k,v in paths.items()}
    write(folder/'locked_paths.json',frozen)
    return d,meta,paths,cal,frozen
@torch.no_grad()
def edge_check(d,p):
    # Held-out label-free sensitivity to one legal edge flip. Do not update parameters.
    model=c.SOMA.unpack(p).eval()
    x,_=d.role('eval',3000,256)
    u,_,r,_=model.encode(x)
    base,_=model.decode(u,r)
    out=[]
    for i,j in itertools.combinations(range(len(model.A)),2):
        a=model.A[i,j].item();k='remove'if a else'add'
        try:six.edge(model,i,j,k)
        except ValueError:continue
        model.A[i,j]=model.A[j,i]=1-a
        pred,_=model.decode(u,r)
        model.A[i,j]=model.A[j,i]=a
        out.append(dict(op=k,i=i,j=j,rms=float((pred-base).square().mean().sqrt()),
                   mse_delta=float((pred-x).square().mean()-(base-x).square().mean())))
    if model.family=='mlp':assert all(t['rms']==0 for t in out)
    return out
def score(d,folder,paths,notify):
    from readout4 import Probe
    probe=Probe(d);out={};cache={};i=0
    for k,v in paths.items():
        if v['run'] in cache:out[k]=cache[v['run']];continue
        samples=[]
        for t,path in sorted(v['points'].items()):
            p=c.fileload(path)
            val=probe.score(p,t)
            assert val['t']==t and len(val['tasks'])==sum(j<=d.phase(t)for _,j,_,_ in d.defs)
            ba=mean(val['tasks'].values());assert 0<=ba<=100
            samples.append(dict(**val,mean_ba=ba))
            i+=1
            if i%5==0:notify('probe',i,len(set(v['run']for v in paths.values()))*23)
        assert samples[-1]['t']==3000
        after=[mean(a['mean_ba']for a in samples if tau<=a['t']<tau+500)for tau in d.edges]
        cache[v['run']]=out[k]=dict(samples=samples,changes=after,primary=mean(after),
                 final=samples[-1]['mean_ba'],edge_check=edge_check(d,p))
    c.save(folder/'head_audit.json',dict(pools=probe.poolhash,heads=probe.info))
    return out
def run_group(f,s,case,arch):
    assert s in P['seeds']and case in P['main']and arch in P['families']and f in P['sources']
    require_core()
    lock=read(ROOT/'policy_lock.json')
    assert lock==lock_state()
    folder=key(f,s,arch)/case
    folder.mkdir(parents=True,exist_ok=True)
    start=time.time()
    def notify(phase,t,goal,**kw):
        progress(folder/'progress.json',phase=phase,t=t,goal=goal,elapsed=time.time()-start,**kw)
    with (folder/'worker.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=folder/'result.json'
        if result.exists():assert read(result)['lock']==c.digest(lock);return
        notify('start',0,3000)
        with tempfile.TemporaryDirectory(dir=folder,prefix='snap_') as tmp:
            d,meta,paths,cal,frozen=setup(f,s,case,arch,folder,Path(tmp),notify)
            notify('probe',0,23*len(set(v['run']for v in paths.values())))
            scored=score(d,folder,paths,notify)
            assert frozen==read(folder/'locked_paths.json')
            group=dict(lock=c.digest(lock),source=f,dataset=d.ds,seed=s,case=case,arch=arch,
                device=d.dev,common=meta['common'],prefix=meta['state'],edges=d.edges,
                calibration=c.digest(cal),scored=scored,policies={})
            for k,v in paths.items():
                gate=k.split('_')[0]
                ops=[h['decision'][gate]for h in v['events']]
                extra=sum(h['updates']-100 for h in v['events'])
                group['policies'][k]=dict(run=v['run'],requests=v['requests'],outcomes=ops,
                    accepted=sum(a!='null'for a in ops),extra=extra,updates=3000+extra,
                    final=v['structure'],seconds=v['seconds'],model_sha=v['model_sha'])
            group.update(elapsed=time.time()-start,finished=time.time())
            write(result,group)
        notify('done',3000,3000)
        print('complete',f,s,case,arch,group['elapsed'],flush=True)
if __name__=='__main__':run_group(sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4])
