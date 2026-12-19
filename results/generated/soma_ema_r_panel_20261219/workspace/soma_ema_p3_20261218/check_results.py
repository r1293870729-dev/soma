"""Standalone, stdlib-only reconstruction of scores and matching from exported rows.
Run with python3 -B check_results.py. Does not access or train a network.
"""
import csv, math, statistics, itertools, hashlib, json, random
from pathlib import Path
from collections import defaultdict
here=Path(__file__).resolve().parent
root=here/'reports'
def read(name):
    with (root/(name+'.csv')).open(encoding='utf-8-sig')as source:return list(csv.DictReader(source))
def key(r):
    return (r['sample'],r['rule'],float(r['lambda_P3']),r['dataset'])
def check(x,y):assert math.isclose(float(x),float(y),abs_tol=1e-10),(x,y)
def sign(xs):
    k=sum(v>0 for v in xs);n=sum(v!=0 for v in xs)
    return sum(math.comb(n,j)for j in range(k,n+1))/(2**n)
def schedule(f,s,a,n):
    if not n:return []
    if a=='periodic':
        gap=max(32,220//n)
        ticks=[(220-gap*(n-1))//2+j*gap for j in range(n)]
    else:
        seed_bytes=json.dumps(['matched-natural-R-v1',f,s,'time'],separators=(',',':')).encode()
        rng=random.Random(int.from_bytes(hashlib.sha256(seed_bytes).digest()[:8],'little')%(2**63-1))
        ticks=[v+31*j for j,v in enumerate(sorted(rng.sample(range(220-31*(n-1)),n)))]
    return [610+10*j for j in ticks]
def audit():
    plan=json.loads((here/'protocol/plan.json').read_text())
    keys=['ema_R','periodic','random']
    ev=defaultdict(list)
    for r in read('decisions'):
        ev[key(r),r['source'],int(r['seed']),r['method']].append(r)
    by_seed=defaultdict(dict)
    trials=read('trajectories')
    for r in trials:
        group=key(r);sample,rule,lam,ds=group
        assert lam>0
        f,s,a=r['source'],int(r['seed']),r['method']
        acts=ev.pop((group,f,s,a),[])
        assert int(r['N'])==len(acts) and int(r['extra_updates'])==40*len(acts)
        ts=[int(t['t'])for t in acts]
        assert all(t%10==0 and 610<=t<=2800 for t in ts)
        assert all(j-i>=320 for i,j in zip(ts,ts[1:]))
        if a!='ema_R':assert ts==schedule(f,s,a,len(acts))
        else:
            for x in acts:
                delay=int(rule.replace('up','').replace('both',''))
                assert int(x['t'])-int(x['alarm'])==delay
                assert float(x['S'])>6.961766684440559
                if rule.startswith('up'):assert x['direction']=='rise'
        d=4;h={'controlled':128,'cifar':4096,'dsprites':8192,'shapes3d':4096}[ds]
        for x in acts:
            assert int(x['dc_before'])==d
            charge=lam*(math.log((d+2)/(d+1))+(3*h+2)*math.log(2048)/2)/2048
            check(min(float(x['J_before']),float(x['J_null']))-float(x['J_grow']),x['G'])
            check(charge,x['charge']);net=float(x['G'])-charge
            check(x['net'],net)
            assert (net>0)==int(x['accepted'])
            d+=int(net>0)
        assert int(r['accepted'])==d-4 and int(r['total_width'])==d+4
        tasks=[float(value) for k,value in r.items()if k.startswith(('S1_','S2_','S3_'))and value]
        assert len(tasks)==dict(controlled=6,cifar=3,dsprites=6,shapes3d=7)[ds]
        check(r['BA'],statistics.fmean(tasks))
        p=by_seed[group,s].setdefault(f,{})
        assert a not in p
        p[a]=r
    assert not ev
    groups=defaultdict(list)
    for r in read('paired'):
        k=key(r);seed=int(r['seed'])
        pairs=by_seed.pop((k,seed))
        assert set(pairs)==(set(plan['controlled'])if k[-1]=='controlled'else{k[-1]})
        for render in pairs.values():
            assert set(render)==set(keys) and len({u['N']for u in render.values()})==1
        vals={a:statistics.fmean(float(u[a]['BA'])for u in pairs.values())for a in keys}
        for a,v in vals.items():check(v,r[a])
        groups[k].append((seed,vals))
    assert not by_seed
    verified=json.loads((root/'verified.json').read_text())
    assert verified['verified'] and verified['count']==len(trials) and verified['n_events']==len(read('decisions'))
    for row in read('summary'):
        vs=groups[key(row)]
        expected=dict(dev=plan['dev'],fresh=plan['holdout'],used=list(range(26301,26313)))[row['sample']]
        assert sorted(i for i,x in vs)==expected
        a=row['arm'];check(row['ba'],statistics.fmean(v[a]for _,v in vs))
        if a!='ema_R':continue
        diffs=[[v[a]-v[b]for _,v in vs]for b in keys[1:]]
        margin=min(statistics.fmean(u)for u in diffs)
        check(margin,row['margin'])
        if row['sample']=='fresh':
            for b,uv in zip(keys[1:],diffs):
                pp=sign(uv)
                t=verified['proofs'][row['dataset']]['tests'][b]
                check(t['p'],pp);check(t['avg'],statistics.fmean(uv))
                assert t['passes']==(pp<=.05/8 and statistics.fmean(uv)>0)
        print(*key(row),'weakest margin %+.4f'%margin)
    if verified['win'] is not None:
        rows=verified['screen'];assert len(rows)==24 and all(r['state']!='pending'for r in rows)
        good=[v for v in rows if len(v['scores'])==4 and all(x['delta']>0 and min(j['k']for j in x['scores'].values())>0 for x in v['scores'])]
        assert min(good,key=lambda x:(-x['floor'],x['cost']))==verified['win']
    print('OK',len(trials),'terminal entries,',len(read('decisions')),'requests')
if __name__=='__main__':audit()
