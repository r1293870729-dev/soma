"""Recompute reported endpoints and integrity checks, independent of torch. No mutation of trajectories."""
from pathlib import Path
import hashlib,math,csv,statistics,sys,json
from statistics import fmean as mean
from collections import defaultdict,Counter
ROOT=Path(__file__).resolve().parent
REPORT=ROOT/'reports'
def read(p):return json.loads((ROOT/p).read_text())
def sha(p):return hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
def report(name,rows):
    if not rows:return
    dst=REPORT/(name+'.csv');tmp=dst.with_suffix('.partial')
    with tmp.open('w',encoding='utf-8-sig',newline='')as h:
        w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
    tmp.replace(dst)
def load_csv(p):
    with (ROOT/p).open(encoding='utf-8-sig')as h:return list(csv.DictReader(h))
def save(p,data):
    file=REPORT/p;tmp=file.with_suffix('.partial')
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    tmp.replace(file)
def avg(v):v=[i for i in v if i is not None];return mean(v)if v else None
def diff(x):return (x>1e-9)-(x< -1.e-9)
def dataset(a):return 'controlled'if a in ['product_fourier','mixed_harmonics']else a
P=read('plans/parents.json');C=read('plans/protocol.json');arms=C['arms']
times=[-100,-50,0,1]+list(range(50,501,50))
def metrics(grid,j):
    old=lambda p:mean(v for k,v in p.items() if int(k[1])<j)
    new=lambda p:mean(v for k,v in p.items() if int(k[1])==j)
    total=lambda p:mean(p.values())
    pre=max(old(g)for g in grid[:3]);post=grid[3:];assert pre>0 and len(post)==11
    assert all(all(int(k[1])<j for k in v) for v in grid[:3])
    assert all(any(int(k[1])==j for k in v) for v in post)
    short=[pre-old(p)for p in post]
    drops=[i for i,z in enumerate(short)if z>1]
    ret=next((times[3+i]for i in range(drops[0]+1,len(post)) if short[i]<=1),None) if drops else None
    return dict(peak=pre,gap=mean(max(0,x)/(pre+1e-12) for x in short)*100,bwt=old(post[-1])-old(grid[2]),
        no_drop=int(not drops),recovery_step=ret,censored=int(bool(drops)and ret is None),
        old=mean(map(old,post)),new=mean(map(new,post)),seen=mean(map(total,post)),end=total(post[-1]),
        end_old=old(post[-1]),end_new=new(post[-1]))
def checklock(d):
    assert all(sha(p)==h for p,h in d.items())
def calibrations():
    ls=[];aux=[]
    for f in P['families']:
        fn=ROOT/'plans'/('thresholds_'+f+'.json')
        if not fn.exists():continue
        q=read(fn);checklock(q['signature'])
        h=q['report']['cover'];fit=q['report']['fit']
        assert math.isclose(q['delta'],max(0,max(fit['best']))) and q['post_null_rollback']
        n=h['diagnostics']
        def ngr(m,low):
            a=[z for z in m if z['low']==low];return sum(z['clear']for z in a),len(a)
        a,b=ngr(h['gradient'],True);c,d=ngr(h['gradient'],False)
        ls.append(dict(f=f,**q['cut'],delta=q['delta'],N=n,eligible=h['eligible'],check_psi=h['counts']['psi'],
            check_ema=h['counts']['ema'],check_variance=h['counts']['variance'],check_wait=h['counts']['wait'],forced=h['n'],
            accepted=h['pass_count'],low_clear=a,low=b,high_clear=c,high=d))
        for a in ['fit','cover']:
            seq=ROOT/'runs'/(f+'_'+str(P[a]))
            for t in range(600,1301,100):
                r=read(seq/f'forced_{t}.json');aux.append(dict(f=f,role=a,t=t,ops=len(r['attempted']),
                    net=max(z['net']for z in r['attempted']),updates=r['updates'],pass_delta=max(z['net']for z in r['attempted'])>q['delta']))
    report('calibration',ls);report('stable_forced',aux)
    return ls
def assemble():
    cal=calibrations();events=[];led=[];clock=[];attempt=[];tasks=[];unique=[];growth=[];cases=[];nums=[];forecast=[]
    for f in P['families']:
        for s in P['eval']:
            name=f+'_'+str(s);p=ROOT/'runs'/name;wk=p/'branches';ready=p/'ready.json'
            status=read(p/'progress.json')if(p/'progress.json').exists()else {}
            stage='failed'if (p/'worker_issue.json').exists()or (ROOT/'logs'/(name+'.error.json')).exists()else 'scored'if(wk/'probe.json').exists()else 'branches' if (wk/'complete.json').exists() else 'parent'if ready.exists()else 'running'if status else 'waiting'
            nums.append(dict(name=name,f=f,s=s,parent=ready.exists(),branched=(wk/'complete.json').exists(),scored=(wk/'probe.json').exists(),t=status.get('t',0),phase=stage))
            if stage!='scored':continue
            r=read(ready);w=read(wk/'schedule.json');b=read(wk/'complete.json');o=read(wk/'probe.json')
            checklock(b['stamp']['signature'])
            assert b['stamp']==w['stamp'] and b['stamp']['parent']==sha(ready)and b['stamp']['cut']==sha(ROOT/'plans'/('thresholds_'+f+'.json'))
            assert o['stamp']['complete']==sha(wk/'complete.json')and o['stamp']['source']==sha(ROOT/'readout4.py')
            assert len(o['parent'])==29 and len(w['windows'])==2
            assert r['edges']==[a['tau']for a in w['windows']] and r['kind']=='test'
            fld=dict(name=name,dataset=dataset(f),source=f,seed=s)
            for v in w['gradient']:forecast.append(dict(**fld,**v))
            a=w['gate']['requests'];eligible=w['gate']['eligible']
            for g in (['ema','Nrandom','Nperiod'],['open100','openPeriod','openRandom'],['periodic','random']):
                assert len({len(a[j]) for j in g})==1
            assert not set(t for j in arms if not j.startswith('open')for t in a[j])-set(eligible)
            for j in arms:
                clock.append(dict(**fld,arm=j,available=len(eligible),raw_count=len(a[j]) if j!='oracle'else sum(z['eligible']>0 for z in w['windows']),
                       post_event_count=sum(x['pick'][j]is not None for x in w['windows'])))
            checks={}
            for t in b['times']:
                m=read(wk/str(t)/'record.json')
                assert m['stamp']==b['stamp']and m['parent_unchanged']and m['arrival']==t
                assert m['pre_file']==r['snapshots'][str(t)]['file_hash'] and len(set(m['bank_keys'].values()))==3
                assert m['updates']==20*(1+len(m['attempted'])) and 0<len(m['attempted'])<=4
                passes=[y['op'] for y in m['attempted'] if y['passes']]
                assert passes==([m['accepted']]if m['accepted']else [])
                assert m['accepted'] is None or (m['follow']['matched']and m['follow']['end']==m['tau']+499 and m['attempted'][-1]['passes'])
                for y in m['attempted']:
                    assert math.isclose(y['net'],min(m['pre'],m['keep'])-y['Jedit']-y['penalty'])
                    assert y['passes']==(y['net']>m['delta'])
                    attempt.append(dict(**fld,t=t,methods='+'.join(m['methods']),op=y['op'],id=y['id'],rank=y['rank'],G=y['gain'],
                        penalty=y['penalty'],net=y['net'],delta=m['delta'],passed=y['passes'],zero_fixed_delta=y['gain']>m['delta'],
                        expansion_only_fixed_delta=y['gain']-y['old_positive_only']>m['delta'],child_hash=y['candidate_hash']))
                unique.append(dict(**fld,t=t,methods='+'.join(m['methods']),accepted=m['accepted'],warm_gain=m['J_null_gain'],
                    decision=m['net'],audit=m['audit'],clear20=m['ordinary'].get('20',{}).get('clear'),clear100=m['ordinary'].get('100',{}).get('clear'),
                    ops=len(m['attempted']),updates=m['updates'],seconds=m['seconds'],follow=2*m.get('follow',{}).get('updates_each',0)))
                checks[t]=m
            assert sum(i['updates'] for i in checks.values())==b['search_steps']
            for idx,z in enumerate(w['windows']):
                tau=z['tau'];j=z['stage'];assert j==idx+2
                for v in read(wk/f'grow{idx}.json')['records']:growth.append(dict(**fld,stage=j,**v))
                for arm in arms:
                    t=z['pick'][arm];m=checks.get(t);yes=bool(m and m['accepted'])
                    if t is not None:assert tau<=t<tau+500 and arm in m['methods']
                    def grid(k):
                        vals=[]
                        for h in times:
                            u=tau-1+h;point=o['parent'][str(u)]
                            if yes and k!='base'and u>=t:point=o['arms'][str(t)][k][str(u)]
                            assert point['t']==u
                            vals.append(point['tasks'])
                        return vals
                    base=grid('base');edit=grid('edit');null=grid('null')
                    if not yes:assert edit==base==null
                    v=metrics(edit,j);vl=metrics(null,j);vb=metrics(base,j)
                    for key in ('seen','old','new','gap','end'):
                        v[key+'_vs_base']=v[key]-vb[key];v[key+'_vs_null']=v[key]-vl[key]
                    events.append(dict(**fld,stage=j,tau=tau,arm=arm,eligible=z['eligible'],t=t,accepted=int(yes),
                        op=m['accepted']if m else None,delay=t-tau if m else None,audit=m['audit']if m else None,updates=m['updates']if m else 0,
                        **v))
                    for h,g,h0 in zip(times,edit,null):
                        for key,val in g.items():tasks.append(dict(**fld,stage=j,arm=arm,offset=h,t=tau+h-1,task=key,BA=val,warm_if_accepted=h0[key]))
            cases.append(dict(**fld,edges=r['edges'],eligible=eligible,grid=w['gate']['trace'],windows=w['windows'],scores=o['parent'],forks=o['arms'],
                inspections={t:dict(accepted=x['accepted'],methods=x['methods'],updates=x['updates'],audit=x['audit'],J_null_gain=x['J_null_gain'])for t,x in checks.items()},
                coverage=r['ref']['cover'],gradient=w['gradient'],counts={k:len(v)for k,v in a.items()}))
    for path,rows in [('events',events),('tasks',tasks),('schedule',clock),('attempts',attempt),('unique_checks',unique),('grow',growth),('gradient',forecast)]:report(path,rows)
    return dict(cal=cal,events=events,clocks=clock,attempts=attempt,unique=unique,growth=growth,cases=cases,progress=nums,forecast=forecast)

def avgkey(q,k):return avg(v[k]for v in q)
def by(q,k,val):return [v for v in q if v[k]==val]
def finalise(r):
    datasets=['controlled','cifar','dsprites','shapes3d'];cases=r['cases']
    groups=[];paired=[];byoperator=[];grow=[];keep={}
    for ds in datasets:
        fams=[f for f in P['families'] if dataset(f)==ds]
        keep[ds]=[i for i in P['eval']if all(any(x['source']==f and x['seed']==i for x in cases)for f in fams)]
        if not keep[ds]:continue
        rows=[v for v in r['events']if v['dataset']==ds and v['seed']in keep[ds]]
        cs=[v for v in r['clocks']if v['dataset']==ds and v['seed']in keep[ds]]
        for a in arms:
            b=by(rows,'arm',a);c=by(cs,'arm',a);yes=[q for q in b if q['accepted']]
            assert len(b)==2*len(keep[ds])*len(fams)
            groups.append(dict(dataset=ds,arm=a,seeds=len(keep[ds]),events=len(b),eligible=sum(x['eligible']for x in b),
               event_support=sum(x['eligible']>0 for x in b),scheduled=sum(v['raw_count']for v in c),
               requests=sum(v['t']is not None for v in b),accepted=len(yes),updates=sum(v['updates']for v in b),
               noedit=1-len(yes)/len(b),audit_positive=sum(x['audit']>0 for x in yes),
               **{k:avgkey(b,k)for k in ['seen','gap','new','old','end','end_old','end_new','no_drop','bwt','seen_vs_base','gap_vs_base','end_vs_base','seen_vs_null','end_vs_null']},
               accepted_seen_vs_null=avgkey(yes,'seen_vs_null'),accepted_end_vs_null=avgkey(yes,'end_vs_null'),
               **{i:sum(v['op']==i for v in yes)for i in ('split','merge','grow','prune')}))
        for seed in keep[ds]:
            u=by(rows,'seed',seed)
            for trig,pat,random in [('ema','periodic','random'),('psi','periodic','random'),('ema','Nperiod','Nrandom'),('open100','openPeriod','openRandom')]:
                for stat in ['gap','seen','end','new','old']:
                    vals=[avgkey(by(u,'arm',k),stat)for k in (trig,pat,random)]
                    d,e,h=vals;coef=-1 if stat=='gap'else 1
                    paired.append(dict(dataset=ds,seed=seed,arm=trig,ref=pat,metric=stat,value=d,periodic=e,random=h,
                            advantage_p=coef*(d-e),advantage_r=coef*(d-h),vs_stronger=min(coef*(d-e),coef*(d-h)),result=diff(min(coef*(d-e),coef*(d-h)))))
        for op in ('split','merge','grow','prune'):
            os=[i for i in r['attempts']if i['dataset']==ds and i['op']==op and i['seed']in keep[ds]]
            ins=[u for u in r['unique']if u['dataset']==ds and u['accepted']==op and u['seed']in keep[ds]]
            paths=[next(x for x in rows if x['name']==i['name']and x['t']==i['t']) for i in ins]
            byoperator.append(dict(dataset=ds,op=op,n=len(os),passed=len(ins),audit_positive=sum(p['audit']>0 for p in ins),
                 win_vs_null=sum(p['seen_vs_null']>0 for p in paths),seen_vs_null=avgkey(paths,'seen_vs_null'),
                 end_vs_null=avgkey(paths,'end_vs_null'),end_vs_base=avgkey(paths,'end_vs_base'),
                 cost_reversed=sum(q['zero_fixed_delta']!=q['passed'] for q in os)))
        for n in (20,40):
            for a in ('legacy','improved'):
                opts=[q for q in r['growth']if q['dataset']==ds and q['arm']==a and q['seed']in keep[ds]and q['n']==n]
                grow.append(dict(dataset=ds,n=n,arm=a,trials=len(opts),passes=sum(t['passed']for t in opts),
                     audit_positive=sum(t['audit_net']>0 for t in opts),**{k:avgkey(opts,k)for k in ['net','audit_net','last_spread','zero_ablation_rms']}))
    summary=[]
    for a,b in [('ema','periodic'),('psi','periodic'),('ema','Nperiod'),('open100','openPeriod')]:
        for k in ['gap','seen','end','old','new']:
            sub=[x for x in paired if x['arm']==a and x['ref']==b and x['metric']==k]
            dsmeans=[(avgkey(by(sub,'dataset',ds),'advantage_p'),avgkey(by(sub,'dataset',ds),'advantage_r')) for ds in datasets if keep[ds]]
            cond=Counter(q['result'] for q in sub)
            summary.append(dict(arm=a,ref=b,metric=k,units=len(sub),win=cond[1],tie=cond[0],loss=cond[-1],
                lead_periodic=avg(q[0]for q in dsmeans),lead_random=avg(q[1]for q in dsmeans),wins_datasets=sum(min(q)>1e-9 for q in dsmeans),
                tie_datasets=sum(abs(min(q))<=1e-9 for q in dsmeans)))
    sig=[]
    for ds in datasets:
        for early in (True,False):
            v=[q for q in r['forecast']if q['dataset']==ds and q['seed']in keep[ds]and(q['early']or not early)]
            a=by(v,'low',True);b=by(v,'low',False)
            sig.append(dict(dataset=ds,window='first200'if early else'all',low=len(a),low_progress=sum(z['clear']for z in a),other=len(b),other_progress=sum(z['clear']for z in b)))
    cnt=[]
    for f in P['families']:
        p=read('tests/'+f+'.json')
        cnt.append(dict(source=f,signature=p['signature'],cases=len(p['checks']),**p['measure']))
    rank=[]
    if (REPORT/'rank_stress.csv').exists():
        rr=load_csv(REPORT/'rank_stress.csv')
        for k in ['stable','rotate','add']:
            for a in ['ordinary','null','legacy','improved']:
                xs=[x for x in rr if x['kind']==k and x['method']==a]
                assert len(xs)==3
                rank.append(dict(kind=k,method=a,**{i:mean(float(q[i]) for q in xs)for i in ['mse','old','incoming','ordinary_mse1100','ordinary_mse1200','ema_R_max']}))
    for name,q in [('outcomes',groups),('paired',paired),('summary',summary),('by_operator',byoperator),('growth',grow),('forecast',sig),('operator_tests',cnt),('stress_summary',rank)]:report(name,q)
    return dict(**r,groups=groups,paired=paired,byoperator=byoperator,grow=grow,kept=keep,summary=summary,sig=sig,tests=cnt,rank=rank)
if __name__=='__main__':
    data=finalise(assemble())
    print('scored',len(data['cases']),data['kept'],'checks',len(data['unique']))
    save('data.json',data)
    for t in data['groups']:
        if t['arm']in ('plain','ema','periodic','random','open100'):
            print(t['dataset'],t['arm'],t['requests'],t['accepted'],round(t['gap'],3),round(t['seen'],3),round(t['end'],3))
