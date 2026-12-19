"""Exploratory, paired estimates. Same seed is always kept together across the datasets."""
from analyse import *
import contextlib,io,random
def tab(name):
    return list(csv.DictReader((R/(name+'.csv')).open(encoding='utf-8-sig')))
def intervals(v):
    # Descriptive paired seed percentile intervals, not adjusted for exploratory endpoint choice.
    if len(v)<10:return None,None
    rng=random.Random(12345)
    b=sorted(sum(rng.choices(v,k=len(v)))/len(v) for i in range(20000))
    return b[499],b[19499]
def enrich():
    with contextlib.redirect_stdout(io.StringIO()):z=calc()
    timings=tab('timing')
    for row in timings:
        for k in ('wait_fraction','covered','wait_with_miss'):row[k]=float(row[k])
    base=['sample','dataset','seed'];b=base+['method']
    # One interval per change and generator. Requiring all arms to have a request is sensitivity only.
    for grp,rows in group(timings,base+['source','stage']).items():
        assert len(rows)==3
        for v in rows:v['common']=int(all(x['covered'] for x in rows))
    bytime=average(timings,b,['wait_fraction','covered','wait_with_miss'])
    ts=[];tim=[];ci=[];sensitivity=[]
    index={(x['sample'],x['dataset'],x['seed']):x for x in z['pairs'] if x['measure']=='BA'}
    for k,blk in group(bytime,base).items():
        w={v['method']:v['wait_fraction']*100 for v in blk}
        step=triplet(blk,'wait_with_miss')
        q=index[k]
        ts.append(dict(**dict(zip(base,k)),**w,earliest=int(w[arms[0]]+1e-9<min(w[arms[1]],w[arms[2]])),earliest_steps=int(step[arms[0]]<min(step[arms[1]],step[arms[2]])),BA_best=q['strict_first']))
    for s in samples:
        for ds in (datasets if s!='fresh'else ['controlled'])+['all']:
            match=lambda r:r['sample']==s and (ds=='all' or ds==r['dataset'])
            x=[v for v in ts if match(v)]
            obs=[v for v in timings if match(v)]
            common=[v for v in obs if v['common']]
            values={a:m(v[a]for v in x)for a in arms}
            condition={a:sum(v['covered']for v in obs if v['method']==a)for a in arms}
            assert len(obs)%3==0
            tim.append(dict(sample=s,dataset=ds,n=len(x),**values,earliest=sum(v['earliest'] for v in x),
                earliest_steps=sum(v['earliest_steps'] for v in x),fast_and_BA=sum(v['earliest']*v['BA_best'] for v in x),
                transitions=len(obs)//3,**{a+'_covered':int(condition[a])for a in arms},common_n=len(common)//3,
                **{a+'_common_steps':m(v['wait_with_miss'] for v in common if v['method']==a)if common else None for a in arms}))
        for name,block in [('dataset_seed',[u for u in z['pairs'] if u['measure']=='BA']),('task_mean',z['tasks']),('task_seed',z['probes'])]:
            v=[r for r in block if r['sample']==s]
            for cut in [0,.1,.5,1.0]:
                sensitivity.append(dict(sample=s,unit=name,minimum_margin=cut,n=len(v),wins=sum(r['vs_better']>cut+1e-9 for r in v)))
        for label,block in [('BA',[v for v in z['pooled']if v['sample']==s and v['measure']=='BA']),
                            ('wait_pct',average([v for v in ts if v['sample']==s],['seed'],arms))]:
            for a in arms[1:]:
                diffs=[r['ema_R']-r[a] for r in block]
                l,h=intervals(diffs)
                ci.append(dict(sample=s,measure=label,control=a,n=len(diffs),mean_delta=m(diffs),
                               lo=l,hi=h,seed_wins=sum(v>(1e-9) for v in (diffs if label=='BA' else [-x for x in diffs]))))
    shared=[]
    for (ds,t),block in group(z['tasks'],['dataset','task']).items():
        m1={k['sample']:k for k in block}
        d=m1['dev'];u=m1['used'];f=m1.get('fresh')
        shared.append(dict(dataset=ds,task=t,dev=d['vs_better'],used=u['vs_better'],fresh=f and f['vs_better'],both=int(d['strict_first']and u['strict_first'])))
    save('consistent_tasks',shared);save('stability',sensitivity);save('timing_summary',tim);save('timing_pairs',ts);save('seed_intervals',ci)
    z.update(time=tim,twins=ts,ci=ci,sensitivity=sensitivity,consistent=shared)
    return z
if __name__=='__main__':
    p=enrich()
    for k in p['time']:
        if k['dataset']=='all':print(k)
    for d in p['ci']:
        if d['lo']is not None:print(d['sample'],d['measure'],d['control'],d['seed_wins'],[round(d[k],3)for k in ['mean_delta','lo','hi']])
    print([d['task'] for d in p['consistent'] if d['both']])

