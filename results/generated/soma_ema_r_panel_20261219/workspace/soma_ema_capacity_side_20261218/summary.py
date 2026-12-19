"""Statistical unit is the seed after averaging both controlled streams."""
from pathlib import Path
from statistics import fmean,median
from collections import Counter
from itertools import product
import math,csv,json,hashlib
here=Path(__file__).resolve().parent
def get(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,v):
    with (here/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as file:
        w=csv.DictWriter(file,list(dict.fromkeys(k for r in v for k in r)))
        w.writeheader();w.writerows(v)
def sign(ema,other):
    ds=[a-b for a,b in zip(ema,other)]
    w=sum(d>1e-9 for d in ds);l=sum(d< -1e-9 for d in ds);n=w+l
    return dict(mean=fmean(ds),median=median(ds),win=w,loss=l,tie=len(ds)-n,
                p=sum(math.comb(n,j) for j in range(w,n+1))/2**n)
seeds=list(range(67101,67113));gens=['product_fourier','mixed_harmonics']
arms=['ema_R','periodic','random']
delays=[0,100]
def check_base():
    assert all(sha(here.parent/p)==v for p,v in get(here/'locked.json').items())
    assert get(here/'refresh_lock.json')==dict(first=sha(here/'locked.json'),config=sha(here/'refresh_spec.json'),script=sha(here/'refresh.py'))
    assert get(here/'width_lock.json')==dict(primary=sha(here/'locked.json'),extra=sha(here/'equal_width_plan.json'),program=sha(here/'equal_width.py'),refresh=sha(here/'refresh.py'))
    assert get(here/'native_lock.json')['script']==sha(here/'native_edit.py')
    for s,f in product(seeds,gens):
        p=here/'streams'/f'{f}_{s}';q=here/'estimated'/p.name
        info=get(p/'manifest.json');D=get(q/'decisions.json');U=get(q/'scores.json')
        assert info['seed']==s and info['source']==f and info['steps']==3000
        assert info['code']==sha(here/'parents.py') and info['trace']==sha(p/'trace.json')
        assert all(sha(p/(t+'.pt'))==h for t,h in info['snapshots'].items())
        assert D['info_hash']==sha(p/'manifest.json') and D['head_hash']==sha(q/'edits.pt')
        assert D['stamp']==U['stamp']==sha(here/'locked.json') and U['decisions']==sha(q/'decisions.json')
        assert len(U['all_results'])==35
        assert all(abs(row['mean_BA']-fmean(row['tasks'].values()))<1.e-9 for row in U['all_results'])
        assert all(len(set(len(t) for t in k.values()))==1 for k in info['schedule'].values())
        for delay,arm in product(delays,arms):
            ev=[v for v in D['choices'].values() if v['arm']==arm and v['delay']==delay]
            assert [v['step'] for v in ev]==info['schedule'][str(delay)][arm]
            assert all(not v['accepted'] or all(g>2*se for g,se in v['confirmation'].values()) for v in ev)
def read_all():
    check_base()
    rows=[];natives=[];events=[];tasks=[];scored=0
    for s,f in product(seeds,gens):
        p=here/'streams'/f'{f}_{s}';q=here/'estimated'/p.name
        info=get(p/'manifest.json');D=get(q/'decisions.json');U=get(q/'scores.json')
        refresh=get(q/'refresh.json');width=get(q/'width.json');native=get(here/'native'/(p.name+'.json'))
        assert refresh['lock']==sha(here/'refresh_lock.json') and refresh['prior']==U['decisions'] and refresh['model']==sha(q/'decoder.pt')
        assert width['lock']==sha(here/'width_lock.json') and width['original']==sha(q/'scores.json')
        assert native['lock']==sha(here/'native_lock.json')
        scored+=U['fitted']
        base=next(r for r in U['all_results'] if r['arm']=='base' and r['lag']==None)
        proj=next(r for r in width['records'] if r['arm']=='projection')
        for delay,arm in product(delays,arms):
            def matched(z):return z['delay']==delay and z['arm']==arm
            T=[z for z in U['all_results'] if matched(z)]
            t=next(z for z in T if z['stage']=='terminal')
            v=next(z for z in refresh['record'] if matched(z))
            w=next(z for z in width['records'] if matched(z))
            assert v['before']==t['rank'] and v['after'] in (0,v['before'])
            assert abs(fmean(v['mse_old'])-t['mean_MSE'])<1.e-10
            assert w['k']==8 or not info['schedule'][str(delay)][arm]
            if not t['rank']:assert t['tasks']==base['tasks']
            if t['rank']==8 and D['choices'][f"{delay}_{arm}_{w['step']}"]['accepted']:
                assert w['tasks']==t['tasks']
            e=[z for z in D['choices'].values() if matched(z)]
            other=[z for z in D['measures'] if matched(z)]
            key=dict(seed=s,source=f,delay=delay,arm=arm)
            for evt in e:
                study=next(z for z in other if z['t']==evt['step'])
                events.append(dict(**key,t=evt['step'],old_rank=evt['old_rank'],proposed=evt['proposed'],
                    proposed_rank=evt['k'],accepted=int(evt['accepted']),kind=evt['final_kind'],
                    active=evt['installed_rank'],base_mse=study['unmodified'],current_mse=study['before'],
                    refit_only_mse=study['refit_only'],deployed_mse=study['deployed']))
            for name,ba in t['tasks'].items():
                tasks.append(dict(**key,task=name,BA=ba,BA_fixed=w['tasks'][name],
                                  BA_base=base['tasks'][name],BA_projection=proj['tasks'][name]))
            extra={}
            for lag in (100,200):
                extra['arrival'+str(lag)]=fmean(r['mean_BA'] for r in T if r['lag']==lag)
                extra['base'+str(lag)]=fmean(r['mean_BA'] for r in U['all_results'] if r['lag']==lag and r['arm']=='base')
            rows.append(dict(**key,n=len(e),approved=sum(x['accepted'] for x in e),
              approved_growth=sum(x['accepted'] and x['installed_rank']>0 for x in e),
              k=t['rank'],k_decoder=v['after'],BA=t['mean_BA'],BA_coupled=t['mean_BA'] if v['after'] else base['mean_BA'],
              BA_base=base['mean_BA'],BA_fixed=w['BA'],BA_projection=proj['BA'],
              mse_base=base['mean_MSE'],mse_raw=t['mean_MSE'],mse_refresh=fmean(v['mse_new']),
              mse_refit_only=fmean(v['mse_reuse']),mse_fixed=w['mse'],
              **extra))
        for arm in arms:
            act=[x for x in native['events'] if x['arm']==arm]
            assert [x['t'] for x in act]==info['schedule']['100'][arm]
            for x in act:
                assert all(mu>2*se for mu,se in x['confirm_gaps'].values()) if x['extra'] else True
                natives.append(dict(seed=s,source=f,arm=arm,step=x['t'],screen=x['selected'],adopt=x['keep'],
                k=x['extra'],updates=x['warm_blocks'],mse_selected=x['mse'][x['keep']],**x['mse']))
    assert len(rows)==144
    return rows,natives,events,tasks,scored
def calculate(rows,natives,events,tasks,scored):
    means=[];pooled=[];comparisons={}
    metrics=[k for k in rows[0] if k not in ['seed','source','arm','delay']]
    for s,d,a in product(seeds,delays,arms):
        q=[v for v in rows if v['seed']==s and v['delay']==d and v['arm']==a]
        assert len(q)==2
        pooled.append(dict(seed=s,delay=d,arm=a,**{k:fmean(i[k] for i in q) for k in metrics}))
    for label,sub in [('all',seeds),('first7',seeds[:7]),('last5',seeds[7:]),('first4',seeds[:4]),('last8',seeds[4:])]:
        for d,a in product(delays,arms):
            vals=[v for v in pooled if v['seed'] in sub and v['delay']==d and v['arm']==a]
            y={k:fmean(i[k] for i in vals) for k in metrics}
            raw=[v for v in rows if v['seed'] in sub and v['delay']==d and v['arm']==a]
            means.append(dict(section=label,delay=d,arm=a,seed_count=len(sub),
                            decoder_uses_new=sum(v['k_decoder']>0 for v in raw),
                            representation_uses_new=sum(v['k']>0 for v in raw),**y))
        for delay in delays:
            def series(arm,k):return [r[k]for r in pooled if r['arm']==arm and r['delay']==delay and r['seed'] in sub]
            for k in ('BA','BA_fixed','BA_coupled','arrival100','arrival200'):
                key=f'{label}_{delay}_{k}'
                x=series('ema_R',k)
                comp={a:sign(x,series(a,k)) for a in arms[1:]}
                comp['both_wins']=sum(u>max(v,w)+1.e-9 for u,v,w in zip(x,series('periodic',k),series('random',k)))
                if k in ('BA','BA_fixed'):
                    for name in ('BA_base','BA_projection'):comp[name]=sign(x,series('ema_R',name))
                comparisons[key]=comp
    for a in arms:
        v=[q for q in natives if q['arm']==a]
        comparisons['native_'+a]=dict(n=len(v),adopt=Counter(r['adopt']for r in v),screen=Counter(r['screen']for r in v),
           mse={key:fmean(z[key]for z in v) for key in ['before','same','standard1','directed1','directed2','directed4','mse_selected']})
    agg=[]
    for d,a in product(delays,arms):
        v=[q for q in events if q['delay']==d and q['arm']==a]
        m={key:fmean(z[key]for z in v) for key in ('base_mse','current_mse','refit_only_mse','deployed_mse')}
        comparisons[f'events_{d}_{a}']=dict(n=len(v),accepted=sum(z['accepted'] for z in v),
                    accepted_growth=sum(z['accepted'] and z['active']>0 for z in v),**m)
        for name in sorted(set(x['task']for x in tasks)):
            q=[x for x in tasks if x['task']==name and x['delay']==d and x['arm']==a]
            agg.append(dict(delay=d,arm=a,task=name,**{k:fmean(v[k]for v in q)for k in ['BA','BA_base','BA_fixed','BA_projection']}))
    comparisons['primary_pass']=all(comparisons['all_100_BA'][c]['mean']>0 and comparisons['all_100_BA'][c]['p']<=.025 for c in arms[1:])
    comparisons.update(n_probes_fitted_without_equal_width=scored,parents=24,seeds=seeds)
    for name,z in [('by_stream',rows),('by_seed',pooled),('means',means),('native_summary',natives),('actions',events),('tasks',tasks),('task_means',agg)]:
        save(name,z)
    (here/'results.json').write_text(json.dumps(comparisons,indent=2,ensure_ascii=False,allow_nan=False))
    for r in means[:6]:
        print(r['arm'],r['delay'],*(f"{key}={r[key]:.6g}"for key in ['BA','BA_fixed','BA_projection','BA_coupled','k','decoder_uses_new','mse_raw','mse_refresh','mse_base']))
    print('primary outcome passes both checks:',comparisons['primary_pass'])
if __name__=='__main__':calculate(*read_all())
