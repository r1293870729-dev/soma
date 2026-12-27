"""No task labels. Independent old fit, two validation halves, audit never used to decide."""
from inspection import *
import gates as G
from statistics import stdev
from parents import lock
def file_sig():
    names=['plans/analysis.json','plans/protocol.json','gates.py','inspection.py','operators4.py','editor5.py','clock4.py']
    return {**lock(),**{k:sha(ROOT/k)for k in names},**{str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'prior').glob('thresholds_*.json'))}}
def checksource(d):
    z=read(d.folder/'ready.json')
    assert z['lock']==lock() and z['s']==d.seed and z['f']==d.fam and z['edges']==d.edges
    return z
def cka(x,y):
    x=x-x.mean(0);y=y-y.mean(0)
    den=(x.T@x).norm()*(y.T@y).norm()
    if den<1e-12:return None
    return min(1.,max(0.,float((x.T@y).square().sum()/den)))
@torch.no_grad()
def examine(m,y,d,t):
    # Antithetic validation reduces random decoder noise; no gradient, no mutable historical moments.
    eps=noise(m,d.name,'v5-eval',t,len(y)).to(d.dev);scores=[];emb=[]
    for a,b in zip(y.split(32),eps.split(32)):
        s1=float(objective(m,a,b,history=None)[0])
        s2=float(objective(m,a,-b,history=None)[0])
        scores.append((s1+s2)*.5)
        c,_,r,_=m.encode(a);emb.append(torch.cat((c,r),1).cpu().double())
    assert len(scores)==8 and all(math.isfinite(z)for z in scores)
    return scores,emb
def comp(a,b,cost):
    x=[v-u for v,u in zip(a,b)];err=stdev(x)/math.sqrt(8)
    halves=[mean(x[:4])-cost,mean(x[4:])-cost]
    return dict(gain=mean(x),se=err,halves=halves,pass_gain=bool(min(halves)>0 and mean(x)>0 and mean(x)-cost>G.A['se']*err))
def judge(p,r,e,cost,op):
    pre=comp(p[0],e[0],cost);null=comp(r[0],e[0],cost)
    delta=[(cka(x,y),cka(x,z))for x,y,z in zip(p[1],r[1],e[1])]
    geo=None;error=None;ok=False
    if all(a is not None and b is not None for a,b in delta):
        diffs=[b-a for a,b in delta];geo=mean(diffs);error=stdev(diffs)/math.sqrt(8);ok=geo>=-error
    protected=op not in ('merge','prune') or ok
    rule=pre['pass_gain']and null['pass_gain'] and protected
    gain=min(pre['gain'],null['gain'])
    return dict(pre=pre,null=null,geometry=geo,geometry_se=error,protected=protected,raw=gain,net=gain-cost,passes=bool(rule))
def inspect5(d,t,policy,inject=False):
    # The decision does not read the seed's switch times, probe set or any downstream performance.
    with isolated():
        start=time.monotonic()
        parent,opt,origin=source_state(d,t);finger=digest([parent.pack(),opt.pack()])
        data,ids=banks(d,t);w,v,z=[data[i]for i in ('warm','eval','audit')]
        m=SOMA.unpack(parent.pack()).to(d.dev)
        props,invalid=evidence(m,w,st.make_obs(d).proj)
        order=rank(props,policy['cdf']);unique={}
        for e in order:unique.setdefault(e['op'],e)
        if set(unique)!=set(OPS):raise RuntimeError(('missing operator',invalid))
        before=length(parent)
        pre=examine(m,v,d,t);del m
        null=warm(Train(*copy_pair(parent,opt),device=d.dev),w,d,t)
        keep=examine(null.m,v,d,t)
        if inject:raise FloatingPointError('injected-after-warm')
        trials=[];chosen=None;win=None
        for prop in unique.values():
            a,b,_=child(parent,opt,prop,d.name,t)
            after=length(a);cost=penalty(before,after)
            tx=warm(Train(a,b,device=d.dev),w,d,t)
            post=examine(tx.m,v,d,t)
            decision=judge(pre,keep,post,cost,prop['op'])
            log=dict(op=prop['op'],id=prop['id'],rank=prop['rank'],candidate=state(tx),K=after['K'],dc=after['dc'],
                deltaL=after['L']-before['L'],penalty=cost,blocks=post[0],**decision)
            log['shadow_archive_margin']=log['net']>policy['delta']
            log['no_cost']=judge(pre,keep,post,0.,prop['op'])['passes']
            trials.append(log)
            if log['passes']and chosen is None:
                chosen=log;win=tx
            del tx,a,b
        assert list(dict.fromkeys(q['op']for q in trials))==list(unique)
        # All 4 are warmed; the first passing candidate in a warm-only ordering is retained.
        audit=None
        if chosen:
            audit=energy(null.m,z,d,t,'J-audit')-energy(win.m,z,d,t,'J-audit')-chosen['penalty']
            registry(*win.snapshot())
        assert digest([parent.pack(),opt.pack()])==finger and sha(d.folder/f'scratch/{t}.pt')==origin['file_hash']
        b=dict(t=t,pre_file=origin['file_hash'],parent=finger,stream=origin['stream'],unchanged=True,bank_keys=ids,
            before=pre[0],null=keep[0],null_hash=state(null),accepted=chosen['op']if chosen else None,
            chosen=chosen['id'] if chosen else None,history_audit=audit,trials=trials,updates=100,
            trained_rows=6400,evaluation_forward_draws=6*2*256,additional_audit_rows=512 if chosen else 0,seconds=time.monotonic()-start)
        return b,win,null
def validate(f):
    d=Source(f,P['cover']);checksource(d)
    sig=file_sig()
    file=d.folder/'cover_v5.json'
    if file.exists():assert read(file)['sig']==sig;return
    policy=G.get('prior/thresholds_'+f+'.json')
    steps=G.records(d.folder/'steps.csv');clk=G.plan(steps,policy['cut'],f,P['cover'])
    G.prefix_test(steps,policy['cut'],f,P['cover'],clk)
    stable=[];start=time.monotonic()
    # Eight forced transactions test whether acceptance is too permissive under no change.
    for t in range(600,1301,100):
        done=d.folder/f'force5_{t}.json'
        if not done.exists():
            rec,a,b=inspect5(d,t,policy);save(done,dict(sig=sig,**rec));del a,b
        rec=read(done);assert rec['sig']==sig;stable.append(dict(t=t,action=rec['accepted'],audit=rec['history_audit']))
        if t in (600,1000,1300):print('stable',d.name,t,round(time.monotonic()-start,2),flush=True)
    p=d.folder/'scratch/600.pt';h=sha(p);rng=torch.get_rng_state().clone();lr=C['optimizer']['lr']
    try:inspect5(d,600,policy,inject=True)
    except FloatingPointError as exc:assert str(exc)=='injected-after-warm'
    else:raise AssertionError('fault test')
    assert h==sha(p) and torch.equal(rng,torch.get_rng_state()) and lr==C['optimizer']['lr']
    save(file,dict(sig=sig,stable=stable,clock=clk,rollback=True))
    print('validated',d.name,len(clk['requests']['ema']),sum(v['action']is not None for v in stable),flush=True)
if __name__=='__main__':
    for f in P['families']:
        if sys.argv[1] not in (f,'cpu'if family(f)=='controlled'else 'gpu'):continue
        home=ROOT/'runs'/label(f,P['cover'])
        while not (home/'ready.json').exists():
            if (ROOT/'logs'/(home.name+'.error.json')).exists():raise RuntimeError('parent failure')
            time.sleep(10)
        validate(f)
        if device(f)=='mps':torch.mps.empty_cache()
