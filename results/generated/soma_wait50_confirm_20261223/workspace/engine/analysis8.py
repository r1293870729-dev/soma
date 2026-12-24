"""Recreate three acceptance rules from append-only records. No PyTorch needed."""
from audit5 import (ROOT,REPORT,P,A,G,read,sha,report,save,checklock,load_csv,mean,av,avg,near,total,
                    datasets,by,sub,dataset,assess,verify_check,family_list)
from collections import Counter
from statistics import stdev
from math import sqrt,isfinite
from pathlib import Path
from itertools import product
from functools import lru_cache
import math,json,random,hashlib
def check_c(r):
    vote=r['compression'];op=r['accepted'];q=r['guard']
    comp=op in ('prune','merge')
    pass_c=bool(op)and(not comp or (q['current']['delta']>0 and q['anchor']['delta']>=-q['anchor']['se']))
    assert vote['screened']==comp and vote['keep']==pass_c
    assert vote['encoder_rows']==(2048 if comp else 0)
    assert vote['seconds']==(q['seconds'] if comp else 0.)
    return dict(v5c=pass_c,whyC='retained'if pass_c else 'base_reject' if not op else 'compression_rejected',
            extraC=vote['encoder_rows'],secondsC=vote['seconds'])
R=read('plans/study.json')
versions=R['versions'];methods=R['arm_order'];arms=['plain',*methods];seeds=R['population']
metrics=['gap','seen','ba_gain','new','old','end','ba_end_gain','gain','gap_help']
sums=['N','accepted','updates','wall','guard_seconds','extra_encodes','checks_in_window','accepted_in_window','positive','harm','holdout_pos','split','merge','grow','prune']
def exact(d,**kw):
    y=by(d,**kw);assert len(y)==1,kw
    return y[0]
def signed(x):return int(x>1e-9)-int(x< -1e-9)
def sign(k):return -1 if k=='gap'else 1
def integrity():
    if not __debug__:raise RuntimeError('Run without -O')
    assert P['eval']==A['seeds']==list(range(122411,122423))
    assert P['cover']==A['cover']==122402
    files=read('plans/frozen.json')['files'];checklock(files)
    for k,h in read('v7lock/frozen.json')['files'].items():
        f='v7lock/'+Path(k).name if k in ('plans/analysis.json','plans/parents.json','plans/study.json')else k
        assert sha(f)==h,k
    for k,h in read('legacy/frozen.json')['files'].items():
        file='legacy/'+Path(k).name if k in ['plans/analysis.json','plans/parents.json','parents.py']else k
        assert sha(file)==h,k
    for doc,allow in [('analysis',{'version','seeds','dataset','cover'}),('parents',{'history','purpose','eval','cover','gate'})]:
        a,b=[read(p+'/'+doc+'.json') for p in ['legacy','plans']]
        assert a.keys()==b.keys() and {k for k in a if a[k]!=b[k]}<=allow
    for p,h in read('vendor/configs/frozen.json')['files'].items():assert sha('vendor/'+p)==h
    for ds in datasets[1:]:
        m=read('plans/'+ds+'_roles.json');assert not m['overlap'] and m['sha']==sha('plans/'+ds+'_roles.npy')
    return files
def audit_guard(rec,parent):
    accepted=bool(rec['accepted'])
    q=rec['guard'];assert accepted==(q is not None)
    if not q:return dict(v6=False,status='base_reject',extra_encodes=0,guard_seconds=0.,current=None,anchor=None,anchor_se=None)
    assert q['at']==rec['t'] and q['old_at']==500 and q['at']>500
    assert q['anchor_hash']==parent['ref']['role_hash']['white']
    assert len({q['anchor_hash'],q['current_hash'],*rec['bank_keys'].values()})==5
    for role in ['current','anchor']:
        a=q[role]
        assert len(a['null'])==len(a['edit'])==8
        diff=[i-j for i,j in zip(a['null'],a['edit'])]
        assert near(a['delta'],mean(diff))and near(a['se'],stdev(diff)/sqrt(8))
    ok=q['current']['delta']>0;old=q['anchor']['delta']>=-q['anchor']['se']
    assert q['keep']==(ok and old) and q['encoder_rows']==2048
    why='retained' if ok and old else 'failed_both' if not ok and not old else 'failed_current' if not ok else 'failed_anchor'
    return dict(v6=q['keep'],status=why,current=q['current']['delta'],anchor=q['anchor']['delta'],
                anchor_se=q['anchor']['se'],extra_encodes=q['encoder_rows'],guard_seconds=q['seconds'])
def covers(files):
    out=[];forced=[]
    for f in P['families']:
        base=ROOT/'runs'/f"{f}_{P['cover']}"
        if not (base/'cover_v5.json').is_file():continue
        a=read(base/'cover_v5.json');p=read(base/'ready.json')
        assert p['s']==P['cover'] and p['f']==f and a['sig']==files and a['rollback'] and len(a['stable'])==8
        assert a['clock']==G.plan(G.records(base/'steps.csv'),read(f'prior/thresholds_{f}.json')['cut'],f,P['cover'])
        z=[]
        for y in a['stable']:
            rec=read(base/f"force5_{y['t']}.json")
            assert rec['accepted']==y['action'] and rec['sig']==files
            verify_check(rec,p)
            z.append(dict(source=f,t=y['t'],v5=bool(rec['accepted']),op=rec['accepted'],**audit_guard(rec,p),**check_c(rec)))
        forced+=z
        out.append(dict(source=f,opportunities=len([q for q in a['clock']['trace'] if q['t']>=610]),
           signals=len(a['clock']['alerts']),requests=len(a['clock']['requests']['ema']),forced=len(z),
           accepted_v5=total(z,'v5'),accepted_v6=total(z,'v6'),accepted_v5c=total(z,'v5c'),rollback=a['rollback']))
    return out,forced
def single(sig,ds,f,s):
    U=sub(ds,f,s);name=U['name'];home=ROOT/'runs'/name
    p=read(home/'ready.json');checklock(p['lock'])
    assert set(map(int,p['snapshots']))==set(read(home/'trial'/'complete.json')['times']) and p['s']==s and p['f']==f
    v=assess(sig,ds,f,s)
    checks={};apps=[];events=[];units=[];plot=[];timeline=[]
    for r in v['checks']:
        t=r['t'];rec=read(home/'trial'/str(t)/'record.json')
        extra={**audit_guard(rec,p),**check_c(rec)}
        checks[t]=dict(**r,**extra)
    trace=v['traces'][0]
    for e in v['events']:
        row=by(v['tasks'],arm=e['arm'],stage=e['stage'])
        assert row and len({t['step']for t in row})==14
        for vtag in versions:
            base=exact(v['events'],arm='plain',stage=e['stage'])
            keep=bool(e['accepted']) and (vtag=='v5'or checks[e['t']][vtag])
            outcome=e if keep else base
            assert e['accepted'] or near(e['seen'],base['seen'])
            events.append({**outcome,'version':vtag,'arm':e['arm'],'t':e['t'],'accepted':int(keep),'op':e['op'] if keep else None,
                       'veto':int(e['accepted'] and not keep),'vs_parent':outcome['seen']-base['seen']})
    for w in trace['windows']:
        j=w['stage'];tau=w['tau']
        key=lambda x:(x['step'],x['task'])
        rows=[r for r in v['tasks']if r['stage']==j];tm={a:{key(t):t for t in by(rows,arm=a)}for a in arms}
        assert all(set(tm[a])==set(tm['plain'])for a in arms)
        for (u,k),base in tm['plain'].items():
            r=dict(**U,stage=j,tau=tau,step=u,task=k,offset=u-tau+1,plain=base['BA'])
            for a in methods:
                z=tm[a][u,k];t=w['pick'][a]
                yes=t is not None and checks[t]['v6']
                r['v5_'+a]=z['BA'];r['v6_'+a]=z['BA'] if yes else base['BA']
                r['v5c_'+a]=z['BA'] if t is not None and checks[t]['v5c'] else base['BA']
                r['warm_'+a]=z['matched']
            plot.append(r)
    for a in methods:
        for t in trace['requests'][a]:
            r=checks[t]
            for tag in versions:
                ok=bool(r['accepted'])and(tag=='v5'or r[tag])
                apps.append(dict(**U,arm=a,version=tag,t=t,inside=int(r['matched_event']is not None),updates=100,
                    op=r['op']if ok else None,accepted=int(ok),observed_v5=r['op'],status=(r['whyC'] if tag=='v5c' else r['status'] if tag=='v6' else 'retained' if ok else 'base_reject'),
                    guard_seconds=r['guard_seconds'] if tag=='v6' else r['secondsC']if tag=='v5c'else 0.,wall=r['wall'],
                    extra_encodes=r['extra_encodes']if tag=='v6'else r['extraC']if tag=='v5c'else 0,
                    paired_gain=r['ba_gain']if ok else 0.,end_gain=r['ba_end_gain']if ok else 0.,
                    positive=int(ok and r['ba_gain']>1.e-9),harm=int(ok and r['ba_gain']< -1.e-9),
                    holdout_pos=int(ok and r['holdout_audit']>0),dim=r['end_dim']if ok else 8,K=r['end_K']if ok else 2))
    for tag,a in product(versions,arms):
        rows=by(apps,version=tag,arm=a);q=by(events,version=tag,arm=a)
        assert len(q)==2 and len(rows)==(0 if a=='plain'else v['verify'][0]['n'])
        z=dict(**U,version=tag,arm=a,N=len(rows),accepted=total(rows,'accepted'),
          checks_in_window=sum(t['t']is not None for t in q),accepted_in_window=total(q,'accepted'),
          **{k:total(rows,k)for k in ['updates','wall','guard_seconds','extra_encodes','positive','harm','holdout_pos']},
          ba_gain=av(rows,'paired_gain')if rows else 0.,ba_end_gain=av(rows,'end_gain')if rows else 0.,
          **{k:av(q,k)for k in ['gap','seen','old','new','end','gain','gap_help']},
          **{op:len(by(rows,op=op))for op in ['split','merge','grow','prune']})
        assert z['updates']==z['N']*100
        if tag=='v5':
            frozen=exact(v['units'],arm=a)
            assert all(near(z[k],frozen[k])for k in [*metrics,'N','accepted','checks_in_window','accepted_in_window','updates'])
        else:
            direct=exact(units,version='v5',arm=a)
            assert z['N']==direct['N'] and z['accepted']<=direct['accepted']
        units.append(z)
    assert sum(r['veto']for r in events)==sum(1 for tag in ('v6','v5c')for r in events if r['version']=='v5'and r['accepted'] and not checks[r['t']][tag])
    for rec in trace['trace']:
        timeline.append(dict(**U,**rec))
    meta=dict(**U,edges=p['edges'],requests=trace['requests'],alerts=trace['alerts'])
    return dict(events=events,applications=apps,checks=list(checks.values()),candidates=v['candidates'],units=units,
                tasks=plot,verify=v['verify'],horizons=v['horizons'],cases=[meta],timeline=timeline)

def classified(out,kept):
    seeds=[];means=[];leaders=[];macro=[]
    for ds in datasets:
        for s in kept[ds]:
            for tag,a in product(versions,arms):
                u=by(out['units'],dataset=ds,seed=s,version=tag,arm=a)
                assert len(u)==len(family_list(ds))
                seeds.append(dict(dataset=ds,seed=s,version=tag,arm=a,**{k:av(u,k)for k in metrics},**{k:total(u,k)for k in sums}))
    shared=[s for s in P['eval']if all(s in kept[d]for d in datasets)]
    for s,tag,a in product(shared,versions,arms):
        u=by(seeds,seed=s,version=tag,arm=a)
        assert len(u)==4
        macro.append(dict(dataset='macro',seed=s,version=tag,arm=a,**{k:av(u,k)for k in metrics},**{k:total(u,k)for k in sums}))
    for ds in [*datasets,'macro']:
        us=kept[ds]if ds!='macro'else shared
        if not us:continue
        for tag in versions:
            d=by(macro if ds=='macro'else seeds,dataset=ds,version=tag)
            for a in arms:
                ls=by(d,arm=a)
                assert len(ls)==len(us)
                means.append(dict(dataset=ds,n=len(us),version=tag,arm=a,**{k:av(ls,k)for k in metrics},**{k:total(ls,k)for k in sums}))
            checks=by(means,dataset=ds,version=tag)
            assert len(set(z['N']for z in checks if z['arm']!='plain'))==1
            for k in metrics:
                u=[]
                for s in us:
                    m,p,r=[exact(d,arm=a,seed=s)[k]for a in methods]
                    u.append([sign(k)*(m-p),sign(k)*(m-r)])
                lead=lambda v:min(mean(c)for c in zip(*v))
                jack=[lead(u[:i]+u[i+1:])for i in range(len(u))]if len(u)>1 else []
                count=Counter(signed(min(i))for i in u)
                leaders.append(dict(dataset=ds,n=len(u),metric=k,version=tag,vs_stronger=lead(u),
                    **{a:exact(checks,arm=a)[k]for a in arms},win=count[1],tie=count[0],loss=count[-1],
                    loo_min=min(jack)if jack else None,loo_max=max(jack)if jack else None))
    return dict(seed_units=seeds,macro_units=macro,groups=means,leaders=leaders,shared=shared)
def quant(y,p):
    k=p*(len(y)-1);j=int(k);return y[j]+(k-j)*(y[min(j+1,len(y)-1)]-y[j])
@lru_cache(None)
def draws(n):
    r=random.Random(R['bootstrap']['seed'])
    return [r.choices(range(n),k=n)for _ in range(R['bootstrap']['reps'])]
def inference(d):
    if len(d['shared'])!=12:return []
    out=[]
    for k in ['gap','seen','ba_gain','new','old','end']:
        for i,(ta,a,tb,b)in enumerate(R['contrasts']):
            vals=[]
            for s in d['shared']:
                units=by(d['macro_units'],seed=s)
                vals.append(sign(k)*(exact(units,version=ta,arm=a)[k]-exact(units,version=tb,arm=b)[k]))
            n=len(vals);delta=mean(vals)
            dist=sorted(sum(vals[t]for t in row)/n for row in draws(n))
            family='original' if i<2 and k in ('gap','seen')else 'compression' if 2<=i<=4 and k=='gap'else 'exploratory'
            pval=sum(abs(sum(a*b for a,b in zip(vals,signs))/n)>=abs(delta)-1.e-12 for signs in product((-1,1),repeat=n))/2**n if family!='exploratory'else None
            jack=[(sum(vals)-x)/(n-1) for x in vals];count=Counter(map(signed,vals))
            out.append(dict(family=family,id=i,metric=k,v1=ta,a=a,v2=tb,b=b,n=n,advantage=delta,lower=quant(dist,.025),upper=quant(dist,.975),
                 win=count[1],tie=count[0],loss=count[-1],p=pval,holm=None,loo_min=min(jack),loo_max=max(jack)))
    for family,num in [('original',4),('compression',3)]:
        h=0.
        tests=by(out,family=family)
        assert len(tests)==num
        for i,t in enumerate(sorted(tests,key=lambda z:z['p'])):
            h=max(h,min(1.,(num-i)*t['p']));t['holm']=h
    return out
def impacts(q):
    out=[];ops=[]
    checks=q['checks']
    for ds in ['all',*datasets]:
        if ds=='all':z=[x for x in checks if x['seed']in q['shared']]
        else:z=[x for x in by(checks,dataset=ds)if x['seed']in q['kept'][ds]]
        if not z:continue
        for a in ['unique',*methods]:
            b=[x for x in z if a=='unique'or a in x['methods'].split('+')]
            pos=by(b,accepted=1);kept=by(pos,v6=True);refused=by(pos,v6=False)
            out.append(dict(dataset=ds,arm=a,checks=len(b),v5=len(pos),v6=len(kept),v5c=len(by(pos,v5c=True)),
                v5c_pos=sum(x['ba_gain']>1e-9 for x in by(pos,v5c=True)),v5c_neg=sum(x['ba_gain']< -1e-9 for x in by(pos,v5c=True)),
                blocked=len(refused),
                pos_kept=sum(x['ba_gain']>1.e-9 for x in kept),neg_kept=sum(x['ba_gain']< -1.e-9 for x in kept),
                pos_lost=sum(x['ba_gain']>1.e-9 for x in refused),neg_avoided=sum(x['ba_gain']< -1.e-9 for x in refused),
                prevented=sum(max(0,-x['ba_gain'])for x in refused),cost=sum(max(0,x['ba_gain'])for x in refused),
                retained_gain=av(kept,'ba_gain'),blocked_gain=av(refused,'ba_gain'),
                **{k:len(by(pos,status=k))for k in ['failed_current','failed_anchor','failed_both']}))
        for op in ('split','merge','grow','prune'):
            b=by(z,op=op);yes=by(b,v6=True);final=by(b,v5c=True);recovered=by(b,v6=False,v5c=True);added=by(b,v6=True,v5c=False)
            ops.append(dict(dataset=ds,op=op,attempts=len(z),base=len(b),v6=len(yes),lost=sum(not x['v6']and x['ba_gain']>1.e-9 for x in b),
                saved=sum(not x['v6']and x['ba_gain']< -1.e-9 for x in b),v5_gain=av(b,'ba_gain'),v6_gain=av(yes,'ba_gain'),v5c=len(final),v5c_gain=av(final,'ba_gain'),
                v5c_pos=sum(x['ba_gain']>1e-9 for x in final),v5c_neg=sum(x['ba_gain']< -1e-9 for x in final),
                restored_pos=sum(x['ba_gain']>1e-9 for x in recovered),restored_neg=sum(x['ba_gain']< -1e-9 for x in recovered),
                blocked_pos=sum(x['ba_gain']>1e-9 for x in added),blocked_neg=sum(x['ba_gain']< -1e-9 for x in added),
                v5c_saved=sum(not x['v5c']and x['ba_gain']< -1e-9 for x in b),v5c_lost=sum(not x['v5c']and x['ba_gain']>1e-9 for x in b)))
    return dict(impact=out,operations=ops)
def build():
    sig=integrity()
    stable,forced=covers(sig)
    d=dict(stable=stable,forced=forced,kept={ds:[]for ds in datasets},status=[])
    for k in ['events','applications','checks','candidates','units','tasks','verify','horizons','cases','timeline']:d[k]=[]
    for s in P['eval']:
        for ds in datasets:
            for f in family_list(ds):
                home=ROOT/'runs'/f'{f}_{s}'
                flags={k:(home/q).exists()for k,q in [('parent','ready.json'),('planned','trial/plan.json'),('complete','trial/complete.json'),('scored','trial/score.json')]}
                d['status'].append(dict(**sub(ds,f,s),**flags))
                if flags['scored']:
                    part=single(sig,ds,f,s)
                    for k,v in part.items():d[k].extend(v)
            if all(x['scored'] for x in by(d['status'],dataset=ds,seed=s)): d['kept'][ds].append(s)
    d.update(classified(d,d['kept']))
    d['contrasts']=inference(d);d.update(impacts(d))
    d['archived']=load_csv('archive/macro.csv')
    if len(d['shared'])==12:
        assert len(d['verify'])==60 and len(d['events'])==1440 and len(d['stable'])==5
        assert len(d['candidates'])==4*len(d['checks'])and len(d['groups'])==60
        assert sum(x['updates']for x in by(d['groups'],dataset='macro',version='v5'))==100*len(by(d['applications'],version='v5'))
    for k,x in d.items():
        if k not in ['shared','kept','cases','archived']:report(k,x)
    save('metrics.json',d)
    print('scored',len(d['verify']),'by dataset',{k:len(v) for k,v in d['kept'].items()},'macro',len(d['shared']),'checks',len(d['checks']),flush=True)
    return d
if __name__=='__main__':build()

