"""Reconstruct clocks, acceptance and task outcomes from portable records with Python stdlib."""
from summarize4 import ROOT,REPORT,read,sha,checklock,metrics,report,save,avg,times,dataset,mean,math,Counter,load_csv
from statistics import stdev
import gates as G
import hashlib,sys,csv
P=G.P;A=G.A;arms=A['methods']
datasets=['controlled','cifar','dsprites','shapes3d']
def by(q,**kw):return [x for x in q if all(x[k]==v for k,v in kw.items())]
def total(ls,k):return sum(x[k]for x in ls)
def av(ls,k):return avg(x[k]for x in ls)
def near(a,b):return math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-9)
def hv(seq):
    h=hashlib.sha256()
    for s in seq:h.update(repr(s).encode())
    return h.hexdigest()
def family_list(ds):return [f for f in P['families']if dataset(f)==ds]
def sub(ds,f,s):return dict(dataset=ds,source=f,seed=s,name=f+'_'+str(s))
def old():
    q=G.get('prior/data.json')
    groups=[];replay=[]
    for ds in datasets:
        for m in ('ema','periodic','random','plain','open100','openPeriod','openRandom'):
            rows=by(q['events'],dataset=ds,arm=m)
            assert len(rows)==6*len(family_list(ds))
            b=by(q['groups'],dataset=ds,arm=m)[0]
            assert av(rows,'gap')==b['gap']and av(rows,'seen')==b['seen']
            groups.append(b)
        for v in by(q['cases'],dataset=ds):
            f=v['source'];s=v['seed'];name=v['name'];z=G.get('prior/thresholds_'+f+'.json')
            steps=G.records('prior/'+name+'/steps.csv')
            clk=G.plan(steps,z['cut'],f,s)
            h=G.get('prior/'+name+'/schedule.json')['gate']
            assert clk['shadows']['level_fixed']==[t for t in h['requests']['ema'] if G.block(t)is not None]
            for w in v['windows']:
                tau=w['tau'];unit=dict(**sub(ds,f,s),stage=w['stage'],tau=tau)
                action=[x for x in by(q['events'],name=name,stage=w['stage'])if x['arm']in arms]
                # Directly compare all 11 assessment times; ties cannot be due to rounding.
                base=by(q['events'],name=name,stage=w['stage'],arm='plain')[0]
                if not any(t['accepted']for t in action):
                    assert all(t['seen']==base['seen']and t['gap']==base['gap']and t['end']==base['end']for t in action)
                inwin=lambda t:tau<=t<tau+500
                row=dict(**unit,same_noedit=int(not any(t['accepted']for t in action)),old_eligible=sum(map(inwin,h['eligible'])),
                    local_eligible=sum(map(inwin,clk['eligible'])),old_ema=int(w['pick']['ema']is not None),
                    **{k:int(any(map(inwin,z)))for k,z in {**clk['shadows'],'new_ema':clk['requests']['ema']}.items()})
                # Vary only the gradient quantile, retain original level R cut.
                fit=G.get(f'prior/{f}_82601/ready.json')['grid']
                for u in [50,80,90,95,99,100]:
                    margin=G.qtile([(a['g']+b['g'])/2 for a,b in zip(fit,fit[1:])],u/100)
                    grid=[b for a,b in zip(v['grid'],v['grid'][1:]) if inwin(b['t'])and max(a['g'],b['g'])<margin]
                    row[f'g{u}']=int(bool(grid))
                assert row['g80']==int(w['eligible']>0)
                replay.append(row)
    return groups,replay,load_csv(ROOT/'prior/disposition_totals.csv')
def verify_check(m,pre):
    assert m['unchanged']and len(set(m['bank_keys'].values()))==3
    assert {r['op']for r in m['trials']}=={'grow','prune','split','merge'} and len(m['trials'])==4
    assert m['updates']==100
    assert pre['snapshots'][str(m['t'])]['file_hash']==m['pre_file']
    assert pre['snapshots'][str(m['t'])]['stream']==m['stream']
    assert [r['rank']for r in m['trials']]==sorted((r['rank']for r in m['trials']),reverse=True)
    for z in m['trials']:
        cost=z['deltaL']*.00016/2048
        assert near(z['penalty'],cost)
        outcomes=[];gains=[]
        assert (z['K'],z['dc'])==dict(split=(3,4),merge=(1,4),grow=(2,5),prune=(2,3))[z['op']]
        for role,k in [('before','pre'),('null','null')]:
            a=[p-q for p,q in zip(m[role],z['blocks'])];se=stdev(a)/math.sqrt(8)
            assert len(a)==8 and near(mean(a),z[k]['gain']) and near(se,z[k]['se'])
            gains.append(mean(a))
            outcomes.append(min(mean(a[:4]),mean(a[4:]))>cost and mean(a)>0 and mean(a)>cost+se)
        guard=z['op']not in ['prune','merge']or(z['geometry']is not None and z['geometry']>=-z['geometry_se'])
        assert z['passes']==(all(outcomes)and guard)and near(min(gains)-cost,z['net'])
    passed=next((z for z in m['trials']if z['passes']),None)
    assert m['accepted']==(passed['op']if passed else None)
def stable():
    out=[]
    for f in P['families']:
        home=ROOT/'runs'/(f+'_'+str(P['cover']));file=home/'cover_v5.json'
        if not file.exists():continue
        c=read(file);checklock(c['sig']);assert c['rollback']and len(c['stable'])==8
        prep=read(home/'ready.json')
        for e in c['stable']:
            m=read(home/('force5_'+str(e['t'])+'.json'));verify_check(m,prep);assert e['action']==m['accepted']
        z=c['clock'];out.append(dict(source=f,dataset=dataset(f),seed=P['cover'],N=len([r for r in z['trace']if r['t']>=610]),
          raw=len(z['shadows']['level_fixed']),up=len(z['shadows']['up_local_wait']),alerts=len(z['alerts']),
          requests=len(z['requests']['ema']),forced=len(c['stable']),accepted=sum(x['action']is not None for x in c['stable']),
          positive=sum(x['audit']is not None and x['audit']>0 for x in c['stable'])))
    return out
def assess(sig,ds,f,s):
    unit=sub(ds,f,s);home=ROOT/'runs'/unit['name'];folder=home/'trial';r=read(home/'ready.json')
    p=read(folder/'plan.json');b=read(folder/'complete.json');o=read(folder/'score.json')
    assert p['stamp']==b['stamp']and p['stamp']['signature']==sig
    assert p['stamp']['cover']==sha(ROOT/'runs'/f"{f}_{P['cover']}"/'cover_v5.json')
    assert p['stamp']['source']==sha(home/'ready.json') and p['stamp']['stream']==sha(home/'steps.csv')
    assert b['plan']==sha(folder/'plan.json')and o['complete']==sha(folder/'complete.json')
    assert len(o['parent'])==29 and len(set(o['pool'].values()))==3
    assert all(min(z['support'])>0 and 0<=z['BA']<=100 for z in o['records'])
    rows=G.records(home/'steps.csv');assert len(rows)==3000
    assert hv([x['order']for x in rows])==r['stream']
    cut=G.get(f'prior/thresholds_{f}.json')['cut']
    clk=G.plan(rows,cut,f,s)
    assert clk==p['clock'] and p['events']==G.event_map(r['edges'],clk)
    req=clk['requests'];n=b['n_each'];assert len(set(len(a)for a in req.values()))==1 and len(req['ema'])==n
    assert sorted(set(t for a in req.values()for t in a))==b['times']
    effects=[];candidates=[];checks={};pairs=[];events=[];shadows=[];tasks=[];combined=[]
    for t in b['times']:
        path=folder/str(t)/'record.json'
        assert b['files'][str(t)]==sha(path)
        m=read(path);assert m['stamp']==p['stamp']and m['t']==t;verify_check(m,r)
        methods=m['methods'];assert methods==[a for a in arms if t in req[a]]
        yes=bool(m['accepted']);event=G.first_pass(t,p['events'])
        assert m['tau']==(event['tau']if event else None)
        assert yes==(str(t)in o['arms'])
        val=0.;end=0.;trajectory={}
        if yes:
            fut=m['future'];assert fut['paired']and fut['updates_each']==fut['end']-t and fut['order']==hv([y['order']for y in rows[t:fut['end']]])
            assert fut['end']==max(t+200,m['tau']+499 if m['tau']else 0)
            branch=o['arms'][str(t)]
            stage=1+sum(t>=tau for tau in r['edges'])
            for h in A['horizons']:
                edit,base=[branch[y][str(t+h)]for y in ['edit','null']]
                assert edit['t']==base['t']==t+h
                assert (base['K'],base['dc'])==(2,4)
                assert set(edit['tasks'])==set(base['tasks'])
                ks=[k for k in edit['tasks']if int(k[1])<=stage]
                vals=[edit['tasks'][k]-base['tasks'][k]for k in ks]
                trajectory[h]=mean(vals)
                for k in ks:pairs.append(dict(**unit,t=t,methods='+'.join(methods),op=m['accepted'],offset=h,task=k,
                     edit=edit['tasks'][k],null=base['tasks'][k],gain=edit['tasks'][k]-base['tasks'][k]))
            val=mean(trajectory.values());end=trajectory[200]
        signals=next((x for x in clk['alerts']if x['request']==t),None)
        best=next((z for z in m['trials']if z['passes']),None)
        rec=dict(**unit,t=t,methods='+'.join(methods),matched_event=m['tau'],accepted=int(yes),op=m['accepted'],ba_gain=val,ba_end_gain=end,
              holdout_audit=m['history_audit'],updates=m['updates'],follow=2*m.get('future',{}).get('updates_each',0),
              wall=m['seconds'],future_wall=m.get('future',{}).get('seconds',0),end_dim=best['dc']+4 if yes else 8,end_K=best['K']if yes else 2,
              shock=signals['start'] if signals else None,sign=signals['direction']if signals else None)
        checks[t]=rec;effects.append(rec)
        for z in m['trials']:
            candidates.append(dict(**unit,t=t,methods=rec['methods'],op=z['op'],ident=z['id'],rank=z['rank'],net=z['net'],cost=z['penalty'],
                pre_gain=z['pre']['gain'],null_gain=z['null']['gain'],pre_se=z['pre']['se'],null_se=z['null']['se'],
                positive_both_halves=all(min(z[k]['halves'])>0 for k in ('pre','null')),geometry_delta=z['geometry'],protected=z['protected'],
                passes=z['passes'],chosen=z['op']==m['accepted'],no_cost=z['no_cost'],old_threshold_only=z['shadow_archive_margin']))
    assert total(effects,'updates')==b['updates']and total(effects,'follow')==b['follow']
    for w in p['events']:
        tau=w['tau'];stage=w['stage'];inwin=lambda t:tau<=t<tau+500
        shadows.append(dict(**unit,tau=tau,stage=stage,
          fixed_opportunity=int(any(inwin(y['t'])and y['eligible_old']for y in clk['trace'])),
          adaptive_opportunity=int(any(inwin(y)for y in clk['eligible'])),
          **{k:int(any(inwin(t)for t in v))for k,v in {**clk['shadows'],**req}.items()}))
        for method in ['plain',*arms]:
            t=w['pick'].get(method);item=checks.get(t);yes=bool(item and item['accepted'])
            vals=[];nulls=[]
            for h in times:
                u=tau+h-1;v=j=o['parent'][str(u)]
                if yes and u>=t:
                    v=o['arms'][str(t)]['edit'][str(u)];j=o['arms'][str(t)]['null'][str(u)]
                assert j['t']==v['t']==u
                vals.append(v['tasks']);nulls.append(j['tasks'])
                for key,y in v['tasks'].items():
                    tasks.append(dict(**unit,stage=stage,tau=tau,arm=method,offset=h,step=u,task=key,BA=y,matched=j['tasks'][key]))
            z=metrics(vals,stage);ref=metrics(nulls,stage)
            events.append(dict(**unit,stage=stage,tau=tau,arm=method,t=t,accepted=int(yes),op=item['op']if yes else None,
                gain=z['seen']-ref['seen'],gap_help=ref['gap']-z['gap'],**z))
    for method in ['plain',*arms]:
        v=[checks[t]for t in req.get(method,[])];e=by(events,arm=method)
        combined.append(dict(**unit,arm=method,N=len(v),accepted=total(v,'accepted'),checks_in_window=sum(x['t']is not None for x in e),
           accepted_in_window=total(e,'accepted'),updates=total(v,'updates'),wall=total(v,'wall'),ba_gain=av(v,'ba_gain')if v else 0.,
           ba_end_gain=av(v,'ba_end_gain')if v else 0.,**{k:av(e,k)for k in ['gap','seen','new','old','end','gain','gap_help']}))
    info=dict(**unit,shots=len(r['snapshots']),probe_calls=len(o['records']),stream=r['stream'],n=n,updates=b['updates'],follow=b['follow'],
         steps=len(rows),checks=len(checks),accepted=total(effects,'accepted'))
    mini=dict(**unit,windows=p['events'],trace=clk['trace'],alerts=clk['alerts'],requests=req,checks=checks,edges=r['edges'])
    return dict(checks=effects,candidates=candidates,horizons=pairs,events=events,funnel=shadows,tasks=tasks,units=combined,verify=[info],traces=[mini])

def build():
    if not __debug__:raise RuntimeError('Python assertions required')
    sig=G.get('plans/frozen.json')['files'];checklock(sig)
    for k,h in G.get('vendor/configs/frozen.json')['files'].items():assert sha(ROOT/'vendor'/k)==h
    for key in datasets[1:]:
        r=G.get('plans/'+key+'_roles.json')
        assert r['overlap']==0 and r['sha']==sha(ROOT/'plans'/(key+'_roles.npy'))
    prior,arch,dis=old()
    data={k:[]for k in ['checks','candidates','horizons','events','funnel','tasks','units','verify','traces']}
    status=[];rnd={}
    for ds in datasets:
        rnd[ds]=[]
        for s in A['seeds']:
            ready=True
            for f in family_list(ds):
                home=ROOT/'runs'/f'{f}_{s}';folder=home/'trial'
                flags=dict(parent=(home/'ready.json').exists(),branch=(folder/'complete.json').exists(),scored=(folder/'score.json').exists())
                status.append(dict(**sub(ds,f,s),**flags))
                if not flags['scored']:ready=False;continue
                x=assess(sig,ds,f,s)
                for k,q in x.items():data[k].extend(q)
            if ready:rnd[ds].append(s)
    groups=[];compare=[];means=[];operators=[];extra=[]
    scores=['seen','gap','old','new','end','ba_gain','ba_end_gain','gain','gap_help']
    for ds,seeds in rnd.items():
        if not seeds:continue
        subrows=[x for x in data['units']if x['dataset']==ds and x['seed']in seeds]
        assert len(subrows)==len(seeds)*len(family_list(ds))*4
        for a in ['plain',*arms]:
            u=by(subrows,arm=a);op=[v for v in data['checks'] if v['dataset']==ds and v['seed']in seeds and a in v['methods'].split('+')]
            yes=by(op,accepted=1)
            group=dict(dataset=ds,arm=a,seeds=len(seeds),parents=len(u),events=len(u)*2,
                **{k:total(u,k)for k in ['N','accepted','updates','checks_in_window','accepted_in_window','wall']},
                **{k:av(u,k)for k in scores},positive=sum(t['ba_gain']>1e-9 for t in yes),positive_audit=sum(t['holdout_audit']>0 for t in yes),
                accepted_gain=av(yes,'ba_gain'),avg_dim=av(op,'end_dim'),K=av(op,'end_K'),
                **{k:len(by(op,op=k))for k in ['split','merge','grow','prune']})
            assert len(op)==group['N']and len(yes)==group['accepted']
            groups.append(group)
        for s in seeds:
            u=by(subrows,seed=s)
            for k in scores:
                coef=-1 if k=='gap'else 1
                v=[av(by(u,arm=a),k)for a in arms]
                x,y=coef*(v[0]-v[1]),coef*(v[0]-v[2])
                dp=min(x,y)
                compare.append(dict(dataset=ds,seed=s,metric=k,ema=v[0],periodic=v[1],random=v[2],
                    vs_periodic=x,vs_random=y,vs_stronger=dp,result=int(dp>1e-9)-int(dp< -1e-9)))
        for k in scores:
            u=by(compare,dataset=ds,metric=k)
            v=av(u,'vs_periodic');r=av(u,'vs_random');dp=min(v,r)
            means.append(dict(dataset=ds,metric=k,seeds=len(u),ema=av(u,'ema'),periodic=av(u,'periodic'),random=av(u,'random'),
                 vs_periodic=v,vs_random=r,vs_stronger=dp,result=int(dp>1e-9)-int(dp< -1e-9),win=len(by(u,result=1)),tie=len(by(u,result=0)),loss=len(by(u,result=-1))))
        for op in ['split','merge','grow','prune']:
            choices=[q for q in data['candidates']if q['dataset']==ds and q['seed']in seeds and q['op']==op]
            yes=[q for q in data['checks']if q['dataset']==ds and q['seed']in seeds and q['op']==op]
            operators.append(dict(dataset=ds,op=op,tested=len(choices),passed=total(choices,'passes'),selected=len(yes),
                    saved_by_guard=sum(not t['protected'] for t in choices),cost_changed=sum(t['no_cost']!=t['passes']for t in choices),
                    positive=sum(t['ba_gain']>1e-9 for t in yes),mean_gain=av(yes,'ba_gain')))
    for k in scores:
        g=by(means,metric=k);b=by(compare,metric=k)
        for omit in [0,*A['seeds']]:
            x=[r for r in b if r['seed']!=omit]
            u=[ds for ds in datasets if by(x,dataset=ds)]
            if not u:continue
            dp=[av(by(x,dataset=ds),'vs_periodic')for ds in u];dr=[av(by(x,dataset=ds),'vs_random')for ds in u]
            extra.append(dict(metric=k,omit=omit,datasets=len(u),win=sum(min(i,j)>1e-9 for i,j in zip(dp,dr)),tie=sum(abs(min(i,j))<=1e-9 for i,j in zip(dp,dr)),
                   lead_p=mean(dp),lead_r=mean(dr),units=len(x),seed_win=len(by(x,result=1)),seed_tie=len(by(x,result=0)),seed_loss=len(by(x,result=-1))))
    d=dict(**data,groups=groups,paired=compare,results=means,summary=extra,operators=operators,kept=rnd,prior=prior,old_gates=arch,
           old_stops=dis,stable=stable(),status=status)
    for k,q in d.items():
        if k not in ('traces','kept'):report(k,q)
    save('metrics.json',d)
    print('paired',rnd,'completed',len(d['verify']),'checks',len(d['checks']),'sets',len(d['stable']),flush=True)
    return d
if __name__=='__main__':build()
