"""Apply time schedules to new, unedited parents. Every assigned opportunity is paid, including rejected and off-event opportunities."""
from guard8 import *
from parents import marks
from readout4 import Probe
import traceback,gc
def sign():
    return {**file_sig(),**{f:sha(ROOT/f)for f in ['plans/timing_replication.json','runner8.py','guard8.py','checked8.py','recover7.py','v7lock/frozen.json','v7lock/analysis.json','v7lock/parents.json','v7lock/study.json','veto7.py','runner7.py','checked7.py','plans/study.json','legacy/frozen.json','legacy/analysis.json','legacy/parents.json','legacy/parents.py','experiment5.py','readout4.py','branch4.py','calibrate4.py','runner6.py','veto6.py','plans/replication.json','archive/frozen.json','archive/analysis.json','archive/parents.json','plans/cifar_roles.npy','plans/dsprites_roles.npy','plans/shapes3d_roles.npy']}}
def ensure_lock():
    sig=sign()
    path=ROOT/'plans'/'frozen.json'
    if not path.exists():raise ValueError('Run runner8.py freeze first')
    assert sig==read(path)['files']
    for k,h in read(ROOT/'vendor/configs/frozen.json')['files'].items():
        assert sha(ROOT/'vendor'/k)==h
    return sig
def validate(f):
    d=Source(f,P['cover']);checksource(d)
    sig=ensure_lock()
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
            rec,a,b=inspect8(d,t,policy);save(done,dict(sig=sig,**rec));del a,b
        rec=read(done);assert rec['sig']==sig;stable.append(dict(t=t,action=rec['accepted'],audit=rec['history_audit']))
        if t in (600,1000,1300):print('stable',d.name,t,round(time.monotonic()-start,2),flush=True)
    p=d.folder/'scratch/600.pt';h=sha(p);rng=torch.get_rng_state().clone();lr=C['optimizer']['lr']
    try:inspect5(d,600,policy,inject=True)
    except FloatingPointError as exc:assert str(exc)=='injected-after-warm'
    else:raise AssertionError('fault test')
    assert h==sha(p) and torch.equal(rng,torch.get_rng_state()) and lr==C['optimizer']['lr']
    save(file,dict(sig=sig,stable=stable,clock=clk,rollback=True))
    print('validated',d.name,len(clk['requests']['ema']),sum(v['action']is not None for v in stable),flush=True)

def prepare(d):
    sig=ensure_lock()
    verified=ROOT/'runs'/label(d.fam,P['cover'])/'cover_v5.json'
    assert read(verified)['sig']==sig
    parent=checksource(d)
    steps=G.records(d.folder/'steps.csv')
    assert len(steps)==3000 and digest([r['order']for r in steps])==parent['stream']
    folder=d.folder/'trial';folder.mkdir(exist_ok=True)
    cut=G.get('prior/thresholds_'+d.fam+'.json')
    clk=G.plan(steps,cut['cut'],d.fam,d.seed)
    G.prefix_test(steps,cut['cut'],d.fam,d.seed,clk)
    # No true boundary supplied until the complete schedules and matches exist.
    events=G.event_map(d.edges,clk)
    stamp=dict(signature=sig,source=sha(d.folder/'ready.json'),stream=sha(d.folder/'steps.csv'),cover=sha(verified))
    plan=dict(clock=clk,events=events,stamp=stamp)
    if (folder/'plan.json').exists():assert read(folder/'plan.json')==plan
    else:save(folder/'plan.json',plan)
    return folder,plan,steps,cut
def future(d,t,tx,null,steps,event,home):
    # Common +200-clock follow-up for every acceptance. Extend through the scored event when applicable.
    points={t+x for x in G.A['horizons']}
    if event:
        tau=event['tau'];points.update(tau-1+i for i in MARKS if tau-1+i>=t)
    assert tx.steps==null.steps==t+20 and max(points)<=2800
    end=max(points);order=[];start=epoch_clock()
    for u in range(t,end+1):
        if u>t:
            x,key=d.online(u);assert key==steps[u-1]['order']
            order.append(key);x=x.to(d.dev)
            for tr in (tx,null):
                stats=tr.update(x,d.name,u)
                if not torch.isfinite(stats).all():raise ValueError('bad continuation')
        if u in points:
            for k,tr in [('edit',tx),('null',null)]:
                assert tr.steps==u+20
                checkpoint(home/f'{k}_{u}.pt',tr.m.pack())
    return dict(t=t,end=end,steps=sorted(points),updates_each=len(order),order=digest(order),seconds=epoch_clock()-start,
               end_edit=state(tx),end_null=state(null),paired=(tx.steps==null.steps))
def run(d):
    home,p,steps,policy=prepare(d)
    if (home/'complete.json').exists():assert read(home/'complete.json')['stamp']==p['stamp'];return
    schedule=p['clock']['requests'];times=sorted(set(t for a in schedule.values()for t in a))
    print('schedule',d.name,schedule,flush=True)
    ss=[]
    for i,t in enumerate(times):
        out=home/str(t);file=out/'record.json';methods=[a for a in schedule if t in schedule[a]]
        event=G.first_pass(t,p['events']);mark(d,'branch',index=i,total=len(times),current=t)
        if not file.exists():
            save(out/'intent.json',dict(stamp=p['stamp'],t=t,methods=methods,seq_hash=steps[t-1]['order']))
            tr,tx,null=inspect8(d,t,policy)
            assert tr['stream']==steps[t-1]['order']
            tr.update(stamp=p['stamp'],methods=methods,tau=event['tau']if event else None)
            if tx is not None:tr['future']=future(d,t,tx,null,steps,event,out)
            assert sha(d.folder/f'scratch/{t}.pt')==tr['pre_file']
            del null,tx
            save(file,tr)
        v=read(file);assert v['stamp']==p['stamp']and v['methods']==methods
        ss.append(v)
        print('inspect',d.name,t,'/'.join(methods),v['accepted'],round(v['seconds']+v.get('future',{}).get('seconds',0),1),flush=True)
    assert all(sum(a in q['methods']for q in ss)==len(schedule['ema'])for a in G.A['methods'])
    save(home/'complete.json',dict(stamp=p['stamp'],plan=sha(home/'plan.json'),files={str(t):sha(home/str(t)/'record.json')for t in times},
        times=times,n_each=len(schedule['ema']),updates=sum(z['updates']for z in ss),
        follow=sum(2*z.get('future',{}).get('updates_each',0)for z in ss)))
    mark(d,'branch',index=len(times),total=len(times),done=True)
def outcome(d):
    home=d.folder/'trial'
    plan=read(home/'plan.json');comp=read(home/'complete.json')
    assert comp['stamp']['signature']==ensure_lock() and comp['plan']==sha(home/'plan.json')
    if (home/'score.json').exists():assert read(home/'score.json')['complete']==sha(home/'complete.json');return
    start=epoch_clock()
    reader=Probe(d);baseline={};arms={}
    for u in sorted(marks(d)|{3000}):
        baseline[u]=reader.score(fileload(d.folder/'points'/f'{u}.pt'),u)
    assert len(baseline)==29
    for t in comp['times']:
        out=home/str(t);rec=read(out/'record.json')
        if not rec['accepted']:continue
        assert rec['future']['paired']
        arms[t]={'edit':{},'null':{}}
        for k in ('edit','null'):
            for u in rec['future']['steps']:
                q=reader.score(fileload(out/f'{k}_{u}.pt'),u);assert q['t']==u
                arms[t][k][u]=q
    assert all(min(x['support'])>0 for x in reader.info)
    save(home/'score.json',dict(complete=sha(home/'complete.json'),pool=reader.poolhash,
        parent=baseline,arms=arms,records=reader.info,seconds=epoch_clock()-start))
    print('scored',d.name,len(reader.info),'calls',round(epoch_clock()-start,1),flush=True)
def batch(kind):
    ensure_lock()
    for seed in P['eval']:
        for f in P['families']:
            if kind not in [f,'cpu'if family(f)=='controlled'else 'gpu']:continue
            name=label(f,seed)
            try:
                for path in [ROOT/'runs'/label(f,P['cover'])/'cover_v5.json',ROOT/'runs'/name/'ready.json']:
                    while not path.exists():
                        if (ROOT/'logs'/(name+'.error.json')).exists():raise RuntimeError('parent failed')
                        time.sleep(9)
                d=Source(f,seed);run(d);outcome(d);del d;gc.collect()
                if device(f)=='mps':torch.mps.empty_cache()
            except Exception:
                save(ROOT/'logs'/f'{name}.trial_failure.json',dict(reason=traceback.format_exc()));raise
if __name__=='__main__':
    if sys.argv[1]=='freeze':
        tests8()
        for k,h in read(ROOT/'v7lock/frozen.json')['files'].items():
            path=ROOT/'v7lock'/Path(k).name if k in ['plans/analysis.json','plans/parents.json','plans/study.json'] else ROOT/k
            assert sha(path)==h,k
        for k,h in read(ROOT/'legacy/frozen.json')['files'].items():
            p=ROOT/'legacy'/Path(k).name if k in ['plans/analysis.json','plans/parents.json','parents.py'] else ROOT/k
            assert sha(p)==h,k
        for filename,fields in [('analysis',{'seeds','cover','version','dataset'}),('parents',{'purpose','gate','history','eval','cover'})]:
            a,b=[read(ROOT/i/(filename+'.json'))for i in ('legacy','plans')]
            assert a.keys()==b.keys() and all(a[k]==b[k]for k in a if k not in fields)
        assert P['eval']==G.A['seeds']==list(range(122411,122423)) and P['cover']==G.A['cover']==122402
        f=ROOT/'plans'/'frozen.json'
        if f.exists():ensure_lock()
        else:
            assert not list((ROOT/'runs').glob('*/trial/plan.json'))
            save(f,dict(files=sign(),time=time.strftime('%Y-%m-%d %H:%M:%S'),note='Locked exact V5, compression-only V5-C and V6 before cover checks and before access to new outcome scores. Unedited parents run independently.'))
        print('locked',sha(f),flush=True)
    else:
        ensure_lock()
        kind=sys.argv[1]
        assert kind in ['cpu','gpu']
        for f in P['families']:
            if kind!=('cpu' if family(f)=='controlled'else 'gpu'):continue
            name=label(f,P['cover'])
            while not (ROOT/'runs'/name/'ready.json').is_file():
                if (ROOT/'logs'/(name+'.error.json')).exists():raise RuntimeError('cover failed')
                time.sleep(7)
            validate(f)
            if device(f)=='mps':torch.mps.empty_cache()
        batch(kind)
