"""Predefined primary paired contrast for the independent waiting-time replication."""
from collections import Counter,defaultdict
from itertools import product
from statistics import fmean,median
from math import isclose
import random
from clocks import edges
from summarize_new import CLOCKS,PLAN,dataset,split,table,ROOT,R,read,sha
DS=('controlled','cifar','dsprites','shapes3d')
CASES=PLAN['main']
CELLS=list(product(DS,CASES))
def wtl(xs):
    return (sum(z>1.e-8 for z in xs),sum(abs(z)<=1.e-8 for z in xs),sum(z< -1.e-8 for z in xs))
def interval(xs):
    assert len(xs)==12
    scale=abs(sum(xs))
    p=sum(abs(sum(a*b for a,b in zip(xs,sgn)))+1.e-11>=scale for sgn in product((-1,1),repeat=12))/4096
    rng=random.Random(20261223)
    vals=sorted(fmean(rng.choices(xs,k=12)) for _ in range(20000))
    def q(a):
        ix=(len(vals)-1)*a; i=int(ix)
        return vals[i]+(ix-i)*(vals[i+1]-vals[i])
    return dict(low=q(.025),high=q(.975),p=p)
def earned(group):
    q={r['clock']:r for r in group}
    assert set(q)==set(CLOCKS)
    assert max(a['plain'] for a in group)-min(a['plain'] for a in group)<1.e-9
    a,b=q['ema50'],q['ema100']
    v={'plain':a['plain'],**{m:q[m]['ba']for m in CLOCKS}}
    v['delta']=a['ba']-b['ba']
    for w in ('50','100'):
        r=q['ema'+w]
        for col in ('vs_plain','vs_warm','old','new','end'):
            v[col+w]=r[col]
        for m in ('period'+w,'random'+w,'period_live','random_live'):
            v['gap'+w+'_'+m]=r['ba']-q[m]['ba']
    return v
def average(rows):
    assert rows
    return {k:fmean(x[k] for x in rows) for k in rows[0]}
def nested_endpoints(series,good):
    out=[]
    if not good:return []
    g=split([x for x in series if x['seed']in good and x['policy']=='late_rep' and x['clock'] in ('ema50','ema100')],'seed','dataset','case')
    for key,rs in g.items():
        for h in (200,300,500):
            vals={}
            for m in ('ema50','ema100'):
                b=[x for x in rs if x['clock']==m]
                assert len(b)==(4 if key[1]=='controlled' else 2)
                vals[m]=fmean(fmean(x['values'][:1+h//50]) for x in b)
            out.append(dict(seed=key[0],dataset=key[1],case=key[2],through=h,vs_plain50=vals['ema50'],vs_plain100=vals['ema100'],delta=vals['ema50']-vals['ema100']))
    return out
def analysis(data):
    pairs={};summary=[];byseed=[]
    for k,r in split([x for x in data['pairs'] if x['stage']==0 and x['policy']=='late_rep'],'dataset','case','seed').items():
        pairs[k]=earned(r)
    pooled={s:average([pairs[d,c,s] for d,c in CELLS])for s in PLAN['seeds'] if all((d,c,s)in pairs for d,c in CELLS)}
    n=len(pooled);good=list(pooled)
    for d,c in CELLS:
        r=[pairs[d,c,s] for s in PLAN['seeds'] if (d,c,s)in pairs]
        if r:
            w,t,l=wtl([z['delta']for z in r])
            summary.append(dict(dataset=d,case=c,n=len(r),**average(r),wins=w,ties=t,losses=l))
    for (d,c,s),row in sorted(pairs.items()):byseed.append(dict(dataset=d,case=c,seed=s,**row))
    raw=[dict(seed=s,timing_seed=PLAN['timing_seed'][str(s)],t1=edges(s)[0],t2=edges(s)[1],**row) for s,row in pooled.items()]
    table('paired_cells',summary);table('paired_by_seed',byseed);table('primary_by_seed',raw)
    nested=nested_endpoints(data['series'],good)
    table('horizons',nested)
    time_view=[]
    if n:
        assert len(nested)==n*24
        for h in (200,300,500):
            rs=[x for x in nested if x['through']==h]
            time_view.append(dict(through=h,**average([{k:x[k]for k in ('vs_plain50','vs_plain100','delta')} for x in rs])))
        assert abs(time_view[-1]['delta']-fmean(x['delta']for x in raw))<2.e-6
    counts=[];breakdown=[]
    if n:
        selected=[x for x in data['assignments'] if x['seed'] in good]
        eligible=[x for x in data['window_rows'] if x['seed'] in good]
        assert len(eligible)==n*20*len(CLOCKS)
        for m in CLOCKS:
            r=[x for x in selected if x['clock']==m];a=[x for x in eligible if x['clock']==m]
            assert len(a)==20*n
            counts.append(dict(clock=m,N=len(r),approved=sum(x['late_rep']for x in r),in_window=sum(x['request']is not None for x in a),deployed=sum(x['deployed'] for x in a),warm_steps=40*len(r),branch_updates=sum(x['physical_updates']for x in r),seconds=sum(x['seconds'] for x in r)))
        blocks=defaultdict(list)
        for unit,group in split(eligible,'dataset','seed','source','case','stage').items():
            arms={r['clock']:r for r in group}
            assert len(arms)==len(CLOCKS)
            a,b=arms['ema50'],arms['ema100']
            w=1/((32 if unit[0]=='controlled' else 16)*n)
            relation='both'if a['request'] and b['request'] else 'only50' if a['request'] else 'only100' if b['request'] else 'neither'
            for key in (('N','same' if a['N']==b['N']else 'different'),('in_window',relation)):
                blocks[key].append((w,a['ba']-b['ba']))
        for key,cats in [('N',['same','different']),('in_window',['both','only50','only100','neither'])]:
            for cat in cats:
                q=blocks[key,cat]
                breakdown.append(dict(type=key,category=cat,windows=len(q),weight=sum(k for k,v in q),contribution=sum(k*v for k,v in q)))
            assert abs(sum(x['weight']for x in breakdown if x['type']==key)-1)<1e-8
            assert abs(sum(x['contribution']for x in breakdown if x['type']==key)-fmean(x['delta'] for x in raw))<1e-8
        table('timing_breakdown',breakdown)
        numbers={x['clock']:x['N'] for x in counts}
        for w in ('50','100'):assert numbers['ema'+w]==numbers['period'+w]==numbers['random'+w]
        table('clock_totals',counts)
    xs=[v['delta']for v in pooled.values()]
    return dict(n=n,breakdown=breakdown,detail=raw,mean=average(list(pooled.values())) if n else None,interval=interval(xs) if n==12 else None,
                median=median(xs) if n else None,wtl=wtl(xs),cells=summary,counts=counts,byseed=byseed,curves=time_view)
