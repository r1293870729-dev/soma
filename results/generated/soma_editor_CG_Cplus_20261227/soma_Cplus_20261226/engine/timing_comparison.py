"""V5-C trigger comparison. See the addendum locked in plans/timing_replication.json."""
from pathlib import Path
import csv, json, math, random, hashlib, statistics
from collections import defaultdict
from functools import lru_cache
from itertools import product
from statistics import fmean as mean
from summarize4 import ROOT, REPORT, read, load_csv, report, sha
plan=read('plans/timing_replication.json')
old=plan['previous_12'];fresh=plan['seeds']
sets=['controlled','cifar','dsprites','shapes3d']; keys=['macro']+sets
policies=['ema','periodic','random']; arms=policies+['plain']
labels=dict(controlled='controlled',cifar='CIFAR / CIFAR-C',dsprites='dSprites',shapes3d='Shapes3D',macro='四集等权',periodic='定期',random='随机',ema='EMA-R',plain='不编辑',before='原 12 个种子',added='新增 12 个种子',pooled='合并 24 个种子')
mean_fields=['seen','gap','old','new','end','ba_gain']
sum_fields=['N','accepted','updates','checks_in_window','accepted_in_window','positive','harm','grow','split','prune','merge','extra_encodes','wall','guard_seconds']
def equal(x,y):
    assert math.isclose(float(x),float(y),abs_tol=1e-9,rel_tol=1e-12),(x,y)
def check_rules():
    locked=read('plans/frozen.json')['files']
    assert locked['plans/timing_replication.json']==sha('plans/timing_replication.json')
    assert read('plans/parents.json')['eval']==read('plans/analysis.json')['seeds']==fresh
    assert len(set(fresh+old))==24 and fresh==list(range(122411,122423))
    for n,h in plan['previous_hashes'].items():assert h==sha('previous/'+n),n
    for n,h in read('previous/frozen.json')['files'].items():
        if n not in ('plans/parents.json','plans/analysis.json','plans/study.json','runner8.py'):
            assert h==locked[n]==sha(n),n
    for n in ('parents','analysis','study'):
        a,b=[read(folder+'/'+n+'.json') for folder in ['previous','plans']]
        for k in ('seeds','eval','cover','population','followup'):
            if k=='seeds' and n=='parents':continue
            for q in (a,b):q.pop(k,None)
        assert a==b, n
    text=(ROOT/'previous/runner8.py').read_text().replace("['runner8.py','guard8.py'", "['plans/timing_replication.json','runner8.py','guard8.py'")
    assert (ROOT/'runner8.py').read_text()==text.replace('122311,122323','122411,122423').replace('122302','122402')
def sign(x):return (x>1.e-9)-(x< -1.e-9)
def wins(vals):return [sum(sign(t)==i for t in vals)for i in (1,0,-1)]
def perm(vals):
    assert len(vals)==12
    # Two-sided exact paired sign randomization, ties included.
    stat=abs(mean(vals))
    return sum(abs(mean(t*s for t,s in zip(vals,mask)))>=stat-1.e-12
               for mask in product((-1,1),repeat=len(vals)))/(2**len(vals))
@lru_cache(None)
def samples(n):
    rng=random.Random(772666)
    return [rng.choices(range(n),k=n) for _ in range(20000)]
def bounds(d):
    n=len(d)
    z=sorted(sum(d[k]for k in row)/n for row in samples(n))
    def q(v):
        a=(len(z)-1)*v;b=int(a)
        return z[b]+(z[b+1]-z[b])*(a-b)
    return q(.025),q(.975)
def holm(rows):
    last=0.
    for m,r in enumerate(sorted(rows,key=lambda x:x['p'])):
        last=max(last,min(1.,r['p']*(len(rows)-m)));r['holm']=last
def unitdata(folder,ids):
    out={}; timing=defaultdict(list)
    for r in load_csv(folder+'/timing_events.csv'):
        key=(int(r['seed']),r['dataset'],r['arm'])
        assert key[0]in ids and key[1]in sets and key[2]in policies
        timing[key].append(r)
    for r in load_csv(folder+'/seed_units.csv'):
        if r['version']!='v5c':continue
        ds,s,a=r['dataset'],int(r['seed']),r['arm']
        assert s in ids and ds in sets and a in arms
        key=(s,ds,a);assert key not in out
        row={k:float(r[k])for k in mean_fields+sum_fields}
        for k in sum_fields[:-2]:
            assert row[k]==int(row[k]);row[k]=int(row[k])
        assert row['updates']==100*row['N']
        assert row['accepted']==sum(row[k]for k in ('prune','grow','merge','split'))
        if a!='plain':
            ts=timing[key];count=4 if ds=='controlled'else 2
            assert len(ts)==count and len({(z['name'],z['stage']) for z in ts})==count
            for u in (200,500):row['h'+str(u)]=mean(float(z['h'+str(u)]) for z in ts)
            row['nwindows']=count
            equal(row['h500']*count,100*row['checks_in_window'])
        out[key]=row
    assert len(out)==len(ids)*4*4
    macro={(int(r['seed']),r['arm']):r for r in load_csv(folder+'/macro_units.csv')if r['version']=='v5c'}
    for s in ids:
        for a in arms:
            d=[out[s,k,a]for k in sets]
            row={k:(sum if k in sum_fields+['nwindows']else mean)(x[k]for x in d)for k in d[0]}
            for k in mean_fields+sum_fields:equal(row[k],macro[s,a][k])
            out[s,'macro',a]=row
        for k in keys:assert len({out[s,k,a]['N']for a in policies})==1
    return out
def cohort(tag,ids,units):
    # Seed is the pairing and resampling unit, at every aggregation level.
    groups=[]; pairs=[]; tests=[]; costs=[]
    for ds in keys:
        tt=[]
        for s in ids:
            data={arm:units[s,ds,arm]for arm in arms}
            ba={arm:x['seen']for arm,x in data.items()}
            z=dict(batch=tag,dataset=ds,seed=s,**ba,delta_periodic=ba['ema']-ba['periodic'],delta_random=ba['ema']-ba['random'],
                delta_strong=ba['ema']-max(ba['periodic'],ba['random']),N=data['ema']['N'])
            for a in policies:
                for k in ('accepted','checks_in_window','accepted_in_window','gap','updates','grow','prune','merge','split'):z[a+'_'+k]=data[a][k]
            tt.append(z)
        pairs.extend(tt)
        u={a:mean(x[a]for x in tt) for a in arms}
        w,t,l=wins([x['delta_strong']for x in tt])
        groups.append(dict(batch=tag,dataset=ds,n=len(ids),**u,over_best=u['ema']-max(u['random'],u['periodic']),
                           over_plain=u['ema']-u['plain'],wins=w,ties=t,losses=l))
        for a in ['periodic','random']:
            x=[b['delta_'+a]for b in tt];lo,hi=bounds(x)
            p=perm(x)if tag=='added'else None
            leave=[(sum(x)-z)/(len(ids)-1)for z in x];w,t,l=wins(x)
            tests.append(dict(batch=tag,dataset=ds,control=a,n=len(ids),delta=mean(x),lo=lo,hi=hi,
                 wins=w,ties=t,losses=l,loo_min=min(leave),loo_max=max(leave),p=p,holm=None))
        for a in policies:
            tr=[units[s,ds,a]for s in ids];result={k:(sum if k in sum_fields+['nwindows']else mean)(q[k]for q in tr)for k in tr[0]}
            costs.append(dict(batch=tag,dataset=ds,arm=a,**result))
    if tag=='added':
        for macro in (True,False):
            family=[z for z in tests if (z['dataset']=='macro')==macro]
            assert len(family)==(2 if macro else 8)
            holm(family)
    for r in groups:
        vs=[q for q in tests if q['dataset']==r['dataset']]
        equal(min(q['delta']for q in vs),r['over_best'])
        r['passes']=all(z['delta']>0 and z['holm']<.05 for z in vs)if tag=='added' else None
    return dict(groups=groups,tests=tests,paired=pairs,costs=costs)
def combined():
    check_rules()
    a=unitdata('previous',old);b=unitdata('reports',fresh)
    rows=[cohort('added',fresh,b),cohort('before',old,a),cohort('pooled',old+fresh,{**a,**b})]
    package={k:[r for c in rows for r in c[k]]for k in rows[0]}
    for k,r in package.items():report('v5c_'+k,r)
    return package
if __name__=='__main__':
    check_rules()
    a=unitdata('previous',old)
    print('Confirmed reference dataset, rules, seed disjointness and old V5-C means.')
    for row in cohort('before',old,a)['groups']:print(row['dataset'],row['ema'],row['over_best'])
