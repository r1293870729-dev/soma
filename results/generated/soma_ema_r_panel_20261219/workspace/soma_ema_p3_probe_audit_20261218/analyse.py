"""Reproduce the aggregate audit with only the Python standard library."""
import csv,json,math,sys,statistics as st
from pathlib import Path
from collections import defaultdict
HERE=Path(__file__).resolve().parent
DATA=HERE/'inputs'
R=HERE/'reports'
R.mkdir(exist_ok=True)
arms=['ema_R','periodic','random']
samples=['dev','used','fresh']
datasets=['controlled','cifar','dsprites','shapes3d']
m=st.fmean
def read(file):return list(csv.DictReader((DATA/(file+'.csv')).open(encoding='utf-8-sig')))
def save(name,rows):
    with (R/(name+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for v in rows for k in v)))
        w.writeheader();w.writerows(rows)
def cmp(a,b):return 1 if a-b>1e-9 else (-1 if a-b< -1e-9 else 0)
def group(rows,by):
    result=defaultdict(list)
    for x in rows:result[tuple(x[c]for c in by)].append(x)
    return result
def average(rows,by,keys):
    return [dict(**dict(zip(by,idx)),**{k:m(x[k]for x in group0)for k in keys})for idx,group0 in group(rows,by).items()]
def wtl(v):return [v.count(j)for j in [1,0,-1]]
def triplet(part,score):
    return {v['method']:v[score] for v in part}
def diff(d):
    return dict(d,vs_periodic=d['ema_R']-d['periodic'],vs_random=d['ema_R']-d['random'],
       vs_better=d['ema_R']-max(d['periodic'],d['random']),strict_first=int(cmp(d['ema_R'],max(d['periodic'],d['random']))>0),
       tied_first=int(cmp(d['ema_R'],max(d['periodic'],d['random']))==0))
def tally(block):
    vals={a:m(v[a]for v in block) for a in arms}
    o=dict(n=len(block),**vals,mean_vs_periodic=vals['ema_R']-vals['periodic'],mean_vs_random=vals['ema_R']-vals['random'],
           mean_vs_higher_mean=vals['ema_R']-max(vals['periodic'],vals['random']),
           first=sum(v['strict_first']for v in block),tied_first=sum(v['tied_first']for v in block),
           first_periodic=sum(cmp(v['periodic'],max(v['ema_R'],v['random']))>0 for v in block),
           first_random=sum(cmp(v['random'],max(v['ema_R'],v['periodic']))>0 for v in block),
           avg_vs_pair_winner=m(v['vs_better']for v in block))
    for a in arms[1:]:
        d=[x['ema_R']-x[a] for x in block]
        w,t,l=wtl([cmp(q,0)for q in d])
        o.update({a+'_W':w,a+'_T':t,a+'_L':l,a+'_median_delta':st.median(d)})
    return o
def calc():
    state=json.loads((DATA/'status.json').read_text())
    trials=read("records");rows=read('task_scores')
    assert len(trials)==297 and len(rows)==1692
    ab=['sample','dataset','seed','source','method']
    indices=group(rows,ab)
    for x in rows:
        n=int(x['classes'])
        x['BA']=float(x['BA']);x['BA_orig8']=float(x['BA_orig8'])
        votes=list(map(int,x['counts'].split()))
        assert len(votes)==n and min(votes)>0 and sum(votes)==512
        for b,h in [('BA','full_hits'),('BA_orig8','restricted_hits')]:
            if state['final'] or x[h]:
                hits=list(map(int,x[h].split()))
                assert len(hits)==n and all(0<=a<=c for a,c in zip(hits,votes))
                assert abs(100*m(q/r for q,r in zip(hits,votes))-x[b])<1e-9
        x['chance_adjusted']=(x['BA']-100/n)/(1-1/n)
        x['added_coords']=x['BA']-x['BA_orig8']
    timings=[]
    assert len(group(trials,ab[:-1]))==99
    for idx,trio in group(trials,ab[:-1]).items():
        assert len(trio)==3 and set(t['method']for t in trio)==set(arms)
        assert all(len({t[q]for t in trio})==1 for q in ['N','extra_updates','role_hash','change2','change3'])
    for t in trials:
        tms=list(map(int,t['steps'].split()))
        for q in ['N','extra_updates','accepted','total_width']:t[q]=int(t[q])
        assert len(tms)==t['N'] and t['extra_updates']==40*t['N'] and t['total_width']==8+t['accepted']
        z=indices.pop(tuple(t[k]for k in ab))
        assert len(z)==dict(controlled=6,cifar=3,dsprites=6,shapes3d=7)[t['dataset']]
        assert abs(m(y['BA']for y in z)-float(t['BA']))<1e-9
        for name in ['BA','BA_orig8','chance_adjusted','added_coords']:
            t[name]=m(y[name]for y in z)
        if not t['accepted']:assert abs(t['added_coords'])<1e-9
        t['MSE']=float(t['MSE'])
        for stage in ['S1','S2','S3']:
            t[stage]=m(y['BA']for y in z if y['task'].startswith(stage+'_'))
        t['equal_stage']=m(t[stage]for stage in ['S1','S2','S3'])
        b2,b3=int(t['change2']),int(t['change3']);delays=[];cov=0
        for j,start,end in [(2,b2,b3),(3,b3,3001)]:
            tt=next((u for u in tms if start<=u<end),None)
            delay=end-start if tt is None else tt-start
            delays.append(delay/(end-start));cov+=int(tt is not None)
            timings.append(dict(**{k:t[k]for k in ab},stage=j,start=start,first=tt,covered=int(tt is not None),
                    wait_with_miss=delay,stage_length=end-start,wait_fraction=delays[-1]))
        t['wait_pct']=100*m(delays)
        t['cover_pct']=50*cov
    assert not indices
    pairs=ab[:3]+['method']
    measures=['BA','equal_stage','chance_adjusted','BA_orig8','added_coords','S1','S2','S3']
    seeds=average(trials,pairs,measures+['MSE','N','extra_updates','accepted','total_width','wait_pct','cover_pct'])
    tasks=average(rows,pairs+['task','classes'],['BA','BA_orig8','chance_adjusted','added_coords'])
    assert len(seeds)==216 and len(tasks)==1206
    measures_by_pair=[];probes=[]
    for idx,block in group(seeds,pairs[:-1]).items():
        assert len(block)==3
        base=dict(zip(pairs,idx))
        for q in measures:
            measures_by_pair.append(dict(**base,measure=q,**diff(triplet(block,q))))
    for idx,block in group(tasks,pairs[:-1]+['task','classes']).items():
        assert len(block)==3
        probes.append(dict(**dict(zip(pairs[:-1]+['task','classes'],idx)),**diff(triplet(block,'BA'))))
    task_stats=[]
    for (s,ds,task,k),block in group(probes,['sample','dataset','task','classes']).items():
        a=tally(block)
        task_stats.append(dict(sample=s,dataset=ds,task=task,classes=int(k),**{**a,**diff({k:a[k]for k in arms})}))
    summary=[];computation=[];macro=[];seed_level=[]
    for s in samples:
        used=[ds for ds in datasets if s!='fresh'or ds=='controlled']
        for ds in used+['all']:
            match=lambda t:t['sample']==s and (ds=='all'or t['dataset']==ds)
            for q in measures:
                block=[v for v in measures_by_pair if match(v) and v['measure']==q]
                summary.append(dict(sample=s,dataset=ds,unit='dataset_seed',measure=q,**tally(block)))
            for name,vals in [('task_mean',task_stats),('task_seed',probes)]:
                sub=[v for v in vals if match(v)]
                summary.append(dict(sample=s,dataset=ds,unit=name,measure='BA',**tally(sub)))
            if ds=='all':continue
            for a in arms:
                ts=[t for t in trials if match(t) and t['method']==a]
                ts2=[t for t in timings if match(t) and t['method']==a]
                ep=[v for v in seeds if match(v) and v['method']==a]
                computation.append(dict(sample=s,dataset=ds,method=a,runs=len(ts),requests=sum(v['N']for v in ts),
                   accepted=sum(v['accepted']for v in ts),extra_updates=sum(v['extra_updates']for v in ts),
                   mean_dim=m(v['total_width']for v in ts),BA=m(v['BA']for v in ep),BA_orig8=m(v['BA_orig8'] for v in ep),
                   added=m(v['added_coords']for v in ep),coverage=sum(t['covered']for t in ts2),transitions=len(ts2),
                   wait_pct=m(v['wait_pct']for v in ep)))
        for q in measures:
            src=[v for v in measures_by_pair if v['sample']==s and v['measure']==q]
            by=average(src,['seed'],arms)
            z=[dict(seed=b['seed'],**diff({a:b[a]for a in arms}))for b in by]
            seed_level.extend(dict(sample=s,measure=q,**b) for b in z)
            macro.append(dict(sample=s,unit='seed_equal_datasets',measure=q,**tally(z)))
        for a in arms:
            by=[t for t in computation if t['sample']==s and t['method']==a]
            h=next(v for v in summary if v['sample']==s and v['dataset']=='all' and v['measure']=='BA'and v['unit']=='dataset_seed')
            assert abs(m(t['BA']for t in by)-h[a])<1e-9
    save('scoreboard',summary);save('task_means',task_stats);save('task_by_seed',probes)
    save('by_seed',measures_by_pair);save('per_seed_macro',seed_level);save('cross_dataset',macro)
    save('budget',computation);save('timing',timings)
    for r in summary:
        if r['dataset']=='all'and r['measure']in ['BA','equal_stage','chance_adjusted','BA_orig8','added_coords']:
            print(r['sample'],r['unit'],r['measure'],r['n'],r['first'],r['tied_first'],r['periodic_W'],r['random_W'],*(round(r[a],3) for a in arms))
    return dict(state=state,summary=summary,tasks=task_stats,probes=probes,pairs=measures_by_pair,eff=computation,macro=macro,pooled=seed_level)
if __name__=='__main__':calc()
