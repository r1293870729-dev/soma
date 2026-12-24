"""Rebuild statistics only from immutable results, no access to optimizer or clock decisions."""
from clocks import ROOT,G,edges,online,schedule
from pathlib import Path
from collections import Counter,defaultdict
from statistics import fmean as avg,median
from functools import lru_cache
import time,json,hashlib,sys,os,math,csv
R=ROOT/'reports'
def read(p):
    try:return json.loads(p.read_text())
    except FileNotFoundError:return {}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,s):
    t=p.with_suffix(p.suffix+'.new');t.write_text(s,encoding='utf-8');t.replace(p)
def table(filename,z):
    if not z:return
    p=R/(filename+'.csv');t=p.with_suffix('.part')
    with t.open('w',encoding='utf-8-sig',newline='')as h:
        w=csv.DictWriter(h,fieldnames=list(z[0]));w.writeheader();w.writerows(z)
    t.replace(p)
def split(z,*cols):
    out=defaultdict(list)
    for r in z:out[tuple(r[n] for n in cols)].append(r)
    return out
def mean(z,k):
    a=[r[k]for r in z if r[k] is not None]
    return avg(a) if a else None
def nt(z,k):return sum(r[k] or 0 for r in z)
def pct(z):return round(z,8)if isinstance(z,float)else z
def maybe(a):return median(a)if a else None
def dataset(f):return 'controlled'if f in PLAN['sources'][:2]else f
def paired(z,d):
    g=split(z,'seed');n=2 if d=='controlled' else 1
    return [r for a in g.values()if len({i['source']for i in a})==n for r in a]
PLAN=read(ROOT/'plan.json')
MODES=['late_rep']
CLOCKS=['ema100','period100','random100','ema50','period50','random50','period_live','random_live']
def eq(a,b):assert abs(a-b)<1e-7,(a,b)
def getscore(raw,mode):
    if not raw or mode=='null':return False
    if mode=='grow':return True
    k,metric=mode.split('_')
    return raw[k]['grow']['J' if metric=='J' else 'rep_safe']
def alert_stats(meta,case,seq,clk,scr):
    out=[]
    ds=meta['dataset'];e=edges(meta['seed'])
    stages=[(0,e[0]),(1,e[1])]if case in PLAN['main']else[(1,e[1])]if case=='one'else[(0,e[0])]
    for i,tau in stages:
        before=avg(w['mse']for w in seq[tau-101:tau-1]);early=avg(w['mse']for w in seq[tau-1:tau+19])
        alerts=[x for x in clk['alerts']if tau<=x['start']<tau+500]
        a=alerts[0]if alerts else {}
        confirmed=None
        if scr:
            sc={x['t']:x for x in scr['observed'][case]}
            confirmed=sc[a['start']]['confirm'] if a else 0
        z=dict(**meta,case=case,stage=i+2,tau=tau,alarm=a.get('start'),up=int(a.get('direction')=='up'),down=int(a.get('direction')=='down'),
               hit=int(bool(a)),lag=(a['start']-tau) if a else None,first_confirm=confirmed,mse_ratio=early/before,
               observable_ticks=sum(610<=t<=2500 and t%10==0 for t in range(tau,tau+500)))
        for key in ('ema50','ema100'):
            times=clk['requests'][key]
            z[key]=next((q for q in times if tau<=q<tau+500),None)
            z[key+'_linked']=int(any(tau<=q['start']<tau+500 and q['request']is not None and q['request']<tau+500 for q in clk['events'][key]))
        out.append(z)
    return out
@lru_cache(maxsize=60)
def alarms(f,s,screenhash):
    home=ROOT/'runs'/f'{f}_{s}';meta=dict(source=f,seed=s,dataset=dataset(f))
    p=read(home/'ready.json');assert p['lock']==sha(ROOT/'parent_lock.json')and p['edges']==edges(s)
    scr=read(home/'screen.json')if screenhash else {}
    out=[];prev=None;initial=None
    for case in PLAN['main']:
        path=home/case;parent=read(path/'parent.json');seq=read(path/'steps.json')
        assert p['units'][case]==sha(path/'parent.json') and parent['steps_sha']==sha(path/'steps.json')and len(seq)==3000
        if case=='abrupt':prev=seq;initial=parent['prefix']
        else:assert initial==parent['prefix'] and seq[:edges(s)[0]-1]==prev[:edges(s)[0]-1]
        ck=schedule(seq,f,s);assert ck==parent['clock']
        out+=alert_stats(meta,case,seq,ck,scr)
    for case in PLAN['negative']:
        path=home/(case+'.json');z=read(path);assert p['units'][case]==sha(path)
        seq=prev[:z['tau']-1]+z['series'];assert len(z['series'])==500
        ck=online(seq,f,s);assert ck==z['clock']
        if case!='one':assert z['prefix']==initial
        out+=alert_stats(meta,case,seq,ck,scr)
    return out
@lru_cache(maxsize=64)
def evaluate(f,s,signature):
    base=dict(source=f,seed=s,dataset=dataset(f))
    h=ROOT/'runs'/f'{f}_{s}';q=read(h/'complete.json');train=read(h/'trained.json')
    assert sha(h/'trained.json')==q['treatment'] and q['lock']==sha(ROOT/'treatment_lock.json')
    events=[];ops=[];measures=[];selected=[];abl=[]
    for case in PLAN['main']:
        home=h/case;cfg=read(home/'parent.json');sc=read(home/'score.json')
        assert sha(home/'score.json')==q['scores'][case] and sc['training']==sha(home/'trained.json')
        clock=cfg['clock'];requests=clock['requests']
        assert set(requests)==set(CLOCKS)
        assert set(sc['arms'])==set(train['index'][case])==set(cfg['snapshots'])
        evt=G.event_map(cfg['edges'],clock);records={}
        for step,arm in sc['arms'].items():
            t=int(step);path=home/'trial'/step/'record.json';r=read(path)
            assert sha(path)==train['index'][case][step] and r['parent_sha']==cfg['snapshots'][step]['file_hash']
            assert set(r['selected_by'])=={m for m in requests if t in requests[m]}
            assert r['late']['grow']['step']==t+100
            records[t]=r
            for m in r['selected_by']:
                selected.append(dict(**base,case=case,clock=m,t=t,window=next((u['stage']for u in evt if u['pick'][m]==t),None),
                    penalty=r['ops']['grow']['penalty'],**{k:int(getscore(r,k))for k in MODES},
                    fit0=r['early']['grow']['j']['gain'],fit100=r['late']['grow']['j']['gain'],
                    rep0=r['early']['grow']['linear']['delta'],rep100=r['late']['grow']['linear']['delta'],physical_updates=r['updates'],seconds=r['seconds']))
                for op in (list(r['ops'])if m=='ema100'else ['grow']):
                    diffs=[];focus=[]
                    for v in (50,100,150,200):
                        z=arm[str(t+v)];assert set(z[op])==set(z['null'])
                        diffs.append(avg(z[op][k]-z['null'][k]for k in r['known']))
                    ops.append(dict(**base,case=case,clock=m,t=t,op=op,stage_at_t=1+sum(x<=t for x in cfg['edges']),
                                   K=r['ops'][op]['K'],dc=r['ops'][op]['dc'],delta=avg(diffs),d50=diffs[0],d100=diffs[1],d150=diffs[2],d200=diffs[3]))
        for m in CLOCKS:
            for mode in MODES:
                for e in evt:
                    tau=e['tau'];j=e['stage'];t=e['pick'][m];a=records.get(t);passed=getscore(a,mode)
                    effective=(t+100*mode.startswith('late')) if passed else None
                    key=dict(**base,case=case,clock=m,policy=mode,stage=j,tau=tau)
                    z=[];trajectory=[]
                    for lag in PLAN['horizons']:
                        u=tau+lag-1
                        plain=sc['parent'][str(u)]
                        arm=sc['arms'][str(t)][str(u)] if t and u>=t else dict(null=plain,grow=plain)
                        null=arm['null'];model=arm['grow'] if effective and effective<=u else null
                        assert set(plain)==set(model)==set(null)
                        b=avg(plain.values());nu=avg(null.values());ba=avg(model.values())
                        diff={k:model[k]-plain[k]for k in plain}
                        o=avg(v for k,v in diff.items() if int(k[1])<j)
                        new=avg(v for k,v in diff.items() if int(k[1])==j)
                        z.append(dict(plain=b,warm=nu,ba=ba,vs_plain=ba-b,vs_warm=ba-nu,warm_alone=nu-b,old=o,new=new))
                        trajectory.append(round(ba-b,6))
                        if m in CLOCKS and mode=='late_rep':
                            for k in model:
                                measures.append(dict(**key,h=lag,task=k,plain=plain[k],warm=null[k],actual=model[k],delta=diff[k]))
                    rec=dict(**key,N=len(requests[m]),request=t,lag=t-tau if t else None,accepted=int(passed),deployed=int(bool(passed and effective<=tau+499)),
                             effective=effective,**{k:mean(z,k)for k in z[0]},end=z[-1]['vs_plain'])
                    eq(rec['vs_plain'],rec['vs_warm']+rec['warm_alone'])
                    events.append(rec)
                    if mode in ('late_rep','grow'):abl.append(dict(**key,values=trajectory))
    return events,ops,measures,selected,abl
def summarize(events,ops,alarms,selected):
    scores=[];count=[];signals=[];structure=[];relative=[];seeds=[]
    for (d,case,method,policy),a in split(events,'dataset','case','clock','policy').items():
        subset=paired(a,d)
        if not subset:continue
        for stage in (0,2,3):
            z=[u for u in subset if not stage or u['stage']==stage]
            key=dict(dataset=d,case=case,clock=method,policy=policy,stage=stage)
            v=split(z,'seed')
            by=[]
            for (s,),q in v.items():
                assert len(q)==(2 if d=='controlled'else 1)*(1 if stage else 2)
                rec=dict(**key,seed=s,**{k:mean(q,k)for k in ('plain','ba','warm','vs_plain','vs_warm','warm_alone','old','new','end')})
                seeds.append(rec);by.append(rec)
            scores.append(dict(**key,n=len(v),windows=len(z),N=sum(x[0]['N']for x in split(z,'source','seed').values()),inside=sum(bool(x['request'])for x in z),
                       accepted=nt(z,'accepted'),deployed=nt(z,'deployed'),median_lag=maybe([x['lag']for x in z if x['request']]),
                       **{k:mean(by,k)for k in ('plain','ba','warm','vs_plain','vs_warm','warm_alone','old','new','end')}))
    for (d,case,policy,j),z in split(seeds,'dataset','case','policy','stage').items():
        if j:continue
        mapping={(x['seed'],x['clock']):x['ba'] for x in z}
        for delay in (50,100):
            k='ema'+str(delay)
            for other in ('plain','warm','period'+str(delay),'random'+str(delay),'period_live','random_live'):
                gaps=[q['ba']-(q[other]if other in ('plain','warm')else mapping[q['seed'],other])for q in z if q['clock']==k]
                relative.append(dict(dataset=d,case=case,policy=policy,clock=k,reference=other,n=len(gaps),delta=avg(gaps),wins=sum(a>1e-8 for a in gaps),
                              ties=sum(abs(a)<=1e-8 for a in gaps),losses=sum(a< -1e-8 for a in gaps)))
    for (ds,k,j),a in split(alarms,'dataset','case','stage').items():
        r=paired(a,ds)
        if r:signals.append(dict(dataset=ds,case=k,stage=j,windows=len(r),hits=nt(r,'hit'),up=nt(r,'up'),down=nt(r,'down'),
                         median_lag=maybe([x['lag'] for x in r if x['hit']]),median_mse_ratio=median(x['mse_ratio']for x in r),
                         **{m:nt(r,m+'_linked') for m in ('ema50','ema100')},confirmed=nt(r,'first_confirm'),confirm_available=sum(x['first_confirm']is not None for x in r)))
    for (d,k,m),a in split(selected,'dataset','case','clock').items():
        count.append(dict(dataset=d,case=k,clock=m,requests=len(a),in_window=sum(x['window']is not None for x in a),
                          **{name:nt(a,name) for name in MODES}))
    for (d,k,m,o),a in split(ops,'dataset','case','clock','op').items():
        # First average requests within a source and seed. This is conditional on having an opportunity.
        z=[mean(u,'delta')for u in split(a,'source','seed').values()]
        structure.append(dict(dataset=d,case=k,clock=m,op=o,requests=len(a),groups=len(z),mean_vs_null=avg(z),positive=sum(x['delta']>0 for x in a)))
    return scores,seeds,relative,count,signals,structure
def stats(export=True):
    ev=[];op=[];task=[];dec=[];sig=[];series=[]
    for s in PLAN['seeds']:
        for f in PLAN['sources']:
            home=ROOT/'runs'/f'{f}_{s}'
            if (home/'ready.json').exists():
                sig+=alarms(f,s,sha(home/'screen.json') if (home/'screen.json').exists() else None)
            if (home/'complete.json').exists():
                a,b,q,r,l=evaluate(f,s,sha(home/'complete.json'))
                ev+=a;op+=b;task+=q;dec+=r;series+=l
    scores,pairs,gaps,counts,signals,ops=summarize(ev,op,sig,dec)
    if export:
        for name,rows in [('events',ev),('per_task',task),('assignments',dec),('alarm_windows',sig),('operations',op),('by_seed',pairs),
                          ('performance',scores),('contrasts',gaps),('signal_summary',signals),('operation_summary',ops),('applications',counts)]:
            table(name,rows)
    return dict(window_rows=ev,assignments=dec,scores=scores,pairs=pairs,gaps=gaps,counts=counts,signals=signals,ops=ops,alarm_rows=sig,series=series)
if __name__=='__main__':
    v=stats()
    for q in v['signals']:print(*[pct(x)for x in q.values()])
    for q in v['scores']:
        if q['clock']in('ema100','period100','random100')and q['stage']==0 and q['policy']=='late_rep':print(*[pct(x)for x in q.values()])
