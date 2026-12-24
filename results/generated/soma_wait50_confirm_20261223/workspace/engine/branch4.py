"""Once-per-event matched timing experiment. All clocks are computed before probe access."""
from calibrate4 import *
from parents import marks
import traceback,gc
def armhash():
    return {**signature(),**{p:sha(ROOT/p)for p in ['branch4.py']}}
def getfile(d,t):
    return d.folder/f'scratch/{t}.pt'
def progress(d,tau,t):
    # Same arrived sample from a role separated from ranking, acceptance and future probes.
    out={}
    x,_=d.role('future',t,256);x=x.to(d.dev)
    for u in [t,t+20,t+100]:
        if u>=tau+500:continue
        m=SOMA.unpack(fileload(getfile(d,u))['model']).to(d.dev)
        with torch.no_grad():
            e=noise(m,d.name,'ordinary-audit',t,len(x)).to(d.dev)
            q=np.array([float(objective(m,a,b)[0])for a,b in zip(x.split(64),e.split(64))])
        if u==t:before=q;continue
        gain=before-q;se=float(gain.std(ddof=1)/2)
        out[u-t]=dict(gain=float(gain.mean()),se=se,clear=bool(gain.mean()>2*se))
    return out
def follow(d,tau,t,tx,null,stream,home):
    assert tx.steps==null.steps==t+20
    positions={tau-1+i for i in MARKS if tau-1+i>=t}
    assert positions
    assert max(positions)==tau+499
    start=epoch_clock()
    checks=[]
    for u in range(t,tau+500):
        if u>t:
            x,order=d.online(u)
            assert order==stream[u-1]['order']
            checks.append(order);x=x.to(d.dev)
            for a in (tx,null):
                y=a.update(x,d.name,u)
                if not torch.isfinite(y).all():raise FloatingPointError('nonfinite followup')
        if u in positions:
            for name,b in [('edit',tx),('null',null)]:
                assert b.steps==u+20
                checkpoint(home/f'{name}_{u}.pt',b.m.pack())
    return dict(begin=t,end=tau+499,future_hash=digest(checks),updates_each=len(checks),steps=sorted(positions),
        matched=tx.steps==null.steps,seconds=epoch_clock()-start,edit_end=state(tx),null_end=state(null))
def process(d):
    f=d.fam;s=d.seed;folder=d.folder/'branches';folder.mkdir(exist_ok=True)
    setp=confirm(f);v=read(setp)
    assert v['signature']==signature()
    r=read(d.folder/'ready.json')
    assert r['lock']==lock() and r['edges']==d.edges
    stamp=dict(signature=armhash(),parent=sha(d.folder/'ready.json'),cut=sha(setp))
    complete=folder/'complete.json'
    if complete.exists():assert read(complete)['stamp']==stamp;return
    gate=policy(r['grid'],v['cut'],f,s)
    windows=external(gate,r['edges'])
    with (d.folder/'steps.csv').open(encoding='utf-8-sig')as h:stream=list(csv.DictReader(h))
    assert digest([z['order']for z in stream])==r['stream']
    clk=folder/'schedule.json'
    if clk.exists():assert read(clk)['stamp']==stamp
    save(clk,dict(stamp=stamp,gate=gate,windows=windows,gradient=gradinfo(r,v['cut'])))
    schedule={}
    for w in windows:
        for a,t in w['pick'].items():
            if t is None:continue
            schedule.setdefault(t,dict(tau=w['tau'],methods=[]))['methods'].append(a)
    print('scheduled',d.name,len(schedule),[w['eligible']for w in windows],flush=True)
    actions=[]
    for i,(t,a) in enumerate(sorted(schedule.items())):
        home=folder/str(t);done=home/'record.json'
        if done.exists():assert read(done)['stamp']==stamp;actions.append(read(done));continue
        mark(d,'branch_progress',current=i,total=len(schedule),step=t)
        tau=a['tau'];start=epoch_clock()
        if sha(getfile(d,t))!=r['snapshots'][str(t)]['file_hash']:raise ValueError('scratch-changed')
        # A failed transaction never commits or changes the frozen parent.
        save(home/'intent.json',dict(stamp=stamp,methods=a['methods'],t=t,gate=digest([q for q in gate['trace']if q['t']<=t]),source=r['snapshots'][str(t)]))
        result,tx,null=transaction(d,t,v['cdf'],v['delta'])
        result.update(a,stamp=stamp,ordinary=progress(d,tau,t))
        if tx is not None:
            result['follow']=follow(d,tau,t,tx,null,stream,home)
        assert sha(getfile(d,t))==result['pre_file']
        del tx,null
        result['seconds_all']=epoch_clock()-start
        save(done,result);actions.append(read(done))
        print(d.name,t,'/'.join(a['methods']),result['accepted'],round(result['seconds_all'],1),flush=True)
    # Diagnostic: the same, non-policy, +100 rounded up snapshot for all candidates and all datasets.
    for j,tau in enumerate(r['edges']):
        path=folder/f'grow{j}.json'
        if not path.exists():
            t=10*math.ceil((tau+99)/10)
            result=grow_study(d,t,v['delta']);result['stamp']=stamp;save(path,result)
        assert read(path)['stamp']==stamp
    save(complete,dict(stamp=stamp,times=sorted(schedule),n=len(schedule),accepted=sum(bool(u['accepted'])for u in actions),
        search_steps=sum(u['updates']for u in actions),future_steps=sum(2*u.get('follow',{}).get('updates_each',0)for u in actions),grow_study_steps=240))
    mark(d,'branch_progress',current=len(schedule),total=len(schedule),complete=True)
    print('branches done',d.name,flush=True)
def queue(kind):
    for s in P['eval']:
        for f in P['families']:
            if kind not in (f,'cpu'if family(f)=='controlled'else 'gpu'):continue
            target=ROOT/'runs'/label(f,s)
            for file in (target/'ready.json',confirm(f)):
                while not file.exists():
                    if (ROOT/'logs'/(label(f,s)+'.error.json')).exists():raise RuntimeError('baseline-failed')
                    time.sleep(15)
            try:
                d=Source(f,s);process(d);del d
                gc.collect()
                if device(f)=='mps':torch.mps.empty_cache()
            except Exception:
                save(target/'branch_error.json',dict(reason=traceback.format_exc()))
                raise
if __name__=='__main__':queue(sys.argv[1])

