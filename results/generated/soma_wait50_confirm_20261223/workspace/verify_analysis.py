"""Independent read-only checks for a published snapshot. Standard library only, no training imports."""
from pathlib import Path
from statistics import fmean
from hashlib import sha256
from collections import defaultdict
import json,csv,sys
root=Path(__file__).resolve().parent
def read(p): return json.loads((root/p).read_bytes())
def rows(n):
    p=root/'reports'/(n+'.csv')
    if not p.exists():return []
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def group(items,keys):
    g=defaultdict(list)
    for x in items:g[tuple(x[k]for k in keys)].append(x)
    return g
def equal(x,y):assert abs(float(x)-float(y))<1e-8,(x,y)
def check():
    locks={}
    for n in ('parent_lock','treatment_lock'):
        locks.update(read(n+'.json')['files'])
    for name,h in locks.items():
        assert sha256((root/name).read_bytes()).hexdigest()==h,name
    print(len(locks),'locked files verified')
    plan=read('plan.json')
    totals=rows('performance')
    inputs=rows('per_task')
    events=rows('events')
    if not inputs:
        print('No scored trajectories to audit yet')
        return
    # Independently recover the displayed policy for every per-task row from the frozen snapshot.
    trajectories=0
    for (source,seed,condition),q in group(inputs,['source','seed','case']).items():
        h=Path('runs')/(source+'_'+seed)/condition
        meta=read(h/'parent.json')
        sc=read(h/'score.json')
        req=meta['clock']['requests']
        for wait in ('50','100'):
            counts=[len(req[t+wait]) for t in ('ema','period','random')]
            assert len(set(counts))==1,counts
        acts={t:read(h/'trial'/str(t)/'record.json') for t in set(t for ts in req.values()for t in ts)}
        for t,r in acts.items():
            assert r['parent_sha']==meta['snapshots'][str(t)]['file_hash']
            assert r['ops']['grow']['penalty']>0
            assert r['ops']['grow']['dc']==5
            assert set(r['ops'])=={'grow'} and r['ops']['grow']['K']==2
            assert abs(r['late']['grow']['cost']-r['ops']['grow']['penalty'])<1.e-12
            assert r['late']['grow']['step']==int(t)+100 and r['updates']>=440
            assert r['late']['grow']['eval']!=r['late']['grow']['current']
        assert meta['edges']==read(h.parent/'ready.json')['edges']
        for m in req:
            assert len(req[m])<=2 and len(set(req[m]))==len(req[m])
            assert set(req[m])<=set(meta['clock']['eligible'])
        for delay in (50,100):
            m='ema'+str(delay)
            events0=meta['clock']['events'][m]
            assert [v['request']for v in events0 if v['request']is not None]==req[m]
            assert all(delay<=v['request']-v['start']<=delay+100 for v in events0 if v['request']is not None)
        for a in q:
            tau=meta['edges'][int(a['stage'])-2];assert int(a['tau'])==tau
            u=tau+int(a['h'])-1
            t=min((t for t in req[a['clock']]if tau<=t<tau+500),default=None)
            task=a['task']
            parent=sc['parent'][str(u)][task]
            warm=model=parent
            if t is not None and t<=u:
                obs=sc['arms'][str(t)][str(u)]
                warm=obs['null'][task]
                v=acts[t]['late']['grow']
                allow=v['linear']['delta']>v['linear']['se'] and v['j']['gain']-v['cost']>=-v['j']['se']
                assert allow==v['rep_safe']
                use=a['policy']=='grow'or(u>=t+100 and allow)
                model=obs['grow'][task] if use else warm
            for k,val in zip(('plain','warm','actual','delta'),(parent,warm,model,model-parent)):
                equal(a[k],val)
        trajectories+=1
    # Recompute task mean at each observation, giving the two stages equal weight.
    keys=['dataset','case','clock','policy']
    task_groups=group(inputs,keys)
    checked=0
    for rec in totals:
        assert rec['policy']=='late_rep'
        g=task_groups[tuple(rec[k]for k in keys)]
        keep=[r for r in g if rec['stage']=='0'or rec['stage']==r['stage']]
        units=[]
        for (s,),z in group(keep,['seed']).items():
            n=2 if rec['dataset']=='controlled'else 1
            if len(set(k['source']for k in z))!=n:continue
            by=group(z,['source','stage','h'])
            assert len(by)==len(plan['horizons'])*n*(1+(rec['stage']=='0'))
            units.append([fmean(fmean(float(r[k])for r in a)for a in by.values()) for k in ('plain','warm','actual')])
        assert len(units)==int(rec['n'])
        p,w,b=[fmean(v)for v in zip(*units)]
        for k,val in zip(('plain','warm','ba','vs_plain','vs_warm','warm_alone'),(p,w,b,b-p,b-w,w-p)):equal(rec[k],val)
        checked+=1
    for row in events:
        equal(float(row['vs_warm'])+float(row['warm_alone']),row['vs_plain'])
    print('scored trajectories',trajectories,'verified task observations',len(inputs),'aggregates',checked,'window contrasts',len(events))
    if '--final' in sys.argv:
        assert trajectories==120 and checked==192 and len(events)==1920
        assert len(rows('primary_by_seed'))==12 and len(rows('paired_by_seed'))==96
        seed_delta=[]
        for rec in rows('primary_by_seed'):
            filt=[z for z in events if z['seed']==rec['seed'] and z['clock']in ('ema50','ema100')]
            def est(m):
                g=group([z for z in filt if z['clock']==m],['dataset','case'])
                assert len(g)==8
                return fmean(fmean(float(z['ba'])for z in sub) for sub in g.values())
            d=est('ema50')-est('ema100')
            equal(d,rec['delta']);seed_delta.append(d)
        print('12 whole paired blocks, mean difference',fmean(seed_delta))
if __name__=='__main__':check()
