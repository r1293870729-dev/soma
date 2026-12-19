"""Read only the selected fixed-budget runs. Build one standalone offline report."""
from pathlib import Path
import sys, csv, math,json,io,hashlib
from statistics import fmean
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import audit_selected as audit
from audit_selected import D,R,p,load,check_headers,policies,dslist,detect,H
from diagnostics import csv_rows
F=Path(__file__).resolve().parent
def key(r):
    return r['dataset'],r['family'],int(r['seed']),r['arm']
def put(f,txt):
    tmp=f.with_suffix(f.suffix+'.tmp')
    tmp.write_text(txt,encoding='utf-8')
    tmp.replace(f)
def as_csv(rows):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
    w.writeheader();w.writerows(rows)
    return f.getvalue()
def near(a,b,tol=1.e-9):
    assert abs(a-b)<tol,(a,b)
def build():
    check_headers()
    cfg=load(D/'core/reference/configs/run.json')
    assert p['seeds']==[9001,9002,9003] and p['dr']==4 and set(p['scale'].values())=={0}
    assert cfg['model']['K']==1 and cfg['batch']==128 and cfg['EMA']['window_samples']==64
    assert cfg['model']['use']==cfg['model']['sep']==cfg['model']['sigma']==0.1
    assert cfg['steps']==3000 and cfg['editor']['grow_mu_sd']==.005
    verified=[];pts=set()
    for ds,fs in dslist.items():
        for family in fs:
            for sd in p['seeds']:
                rows,_,paths=audit.verify_one('fixed','dev',ds,family,sd,True)
                verified+=rows;pts.update(paths)
    assert len(verified)==len(pts)==45
    rr={key(r):r for r in csv_rows('trajectories')if r['mode']=='fixed' and r['split']=='dev'}
    logs={(key(r),int(r['index'])):r for r in csv_rows('events') if r['mode']=='fixed'and r['split']=='dev'}
    assert len(rr)==45 and len(logs)==90
    out=[];cards=[];cases=[];summary=[];comp=[];ver=[]
    for r in verified:
        base=rr[key(r)]
        assert r['path']==base['path']
        near(r['BA'],float(base['BA']));near(r['MSE'],float(base['MSE']))
        ds,f,sd,a=key(r)
        src=D/r['path']
        probe=load(src.with_name('probe_'+src.name)); raw=load(src)
        tasks=probe['tasks']; ncoord=math.prod(cfg['datasets'][ds]['shape'])
        ck=cfg['datasets'][ds].get('channels')
        h=128 if not ck else ck[-1]*(cfg['datasets'][ds]['shape'][1]//(2**len(ck)))**2
        req=load(src.parent/'done.json')['arms']['up100' if a=='ema_R' else a]['requests']
        edges=p['layouts'][str(sd)]
        common=dict(dataset=ds,family=f,seed=sd,arm=a)
        acts=[]
        for j,(e,u) in enumerate(zip(raw['edits'],req)):
            row=logs[key(r),j+1]
            d=4+j;t=e['t']
            assert u['t']==int(row['t'])==t and e['new_width']==d+1
            assert e['grow'] and e['cut']==0 and int(row['accepted'])==1
            near(e['unit_cost'], (math.log((d+2)/(d+1))+(3*h+2)*math.log(2048)/2)/2048)
            near(e['net_before_penalty'],float(row['gain']))
            alarm=u['signal_at']; at=raw['rows'][t-1]
            assert at['dc']==d and raw['rows'][t]['dc']==d+1
            score=detect(raw['rows'][:alarm])if alarm else None
            if alarm:
                assert score['exceeds'] and t-alarm==100 and a=='ema_R'
                near(score['score'],u['score'])
            if u['reason']=='deadline':
                assert ds=='cifar'and j==0 and t==1650
            nll=at['loss']-.01*at['kl']-at['aux']
            from_mse=ncoord*(50*at['mse']+math.log(.1*math.sqrt(2*math.pi)))
            near(nll,from_mse,max(.0001,abs(nll)*1e-5))
            ev=dict(**common,index=j+1,switch=edges[j],alarm=alarm,when=t,reason=u['reason'],d=d,h=h,
                raw_cost=e['unit_cost'],multiplier=p['scale'][f],applied=e['cut'],gain=e['net_before_penalty'],retained=int(e['grow']),
                Jpre=e['pre']['J'],Jnull=e['local_null']['J'],Jgrow=e['child']['J'],MSEpre=e['pre']['mse'],MSEnull=e['local_null']['mse'],MSEgrow=e['child']['mse'],
                alarm_score=u['score'],ref_median=score['median']if score else None,ref_scale=score['scale']if score else None,
                block1=score['first']if score else None,block2=score['last']if score else None,
                R_alarm=raw['rows'][alarm-1]['R']if alarm else None,R_edit=at['R'],train_loss=at['loss'],train_MSE=at['mse'],
                NLL_derived=nll,train_KL=at['kl'],KL_weighted=.01*at['kl'],sep_weighted=at['aux'],use_weighted=0.0,extra_updates=40,retained_updates=20)
            acts.append(ev);out.append(ev)
        v=dict(**common,BA=probe['BA'],MSE=probe['mse'],validation=probe['validation'],tasks=tasks,events=acts,edges=edges)
        cases.append(v)
        cards.append(dict(**common,BA=v['BA'],MSE=v['MSE'],step1=acts[0]['when'],step2=acts[1]['when'],**tasks))
    agg=load(R/'selected.json')['summary']
    for ds,fs in dslist.items():
        scores={};behind={}
        for a in policies:
            sub=[r for r in cases if r['dataset']==ds and r['arm']==a]
            assert len(sub)==len(fs)*3
            v=next(x for x in agg if x['mode']=='fixed' and x['split']=='dev' and x['dataset']==ds and x['arm']==a)
            seedBA=[fmean(e['BA']for e in sub if e['seed']==s)for s in p['seeds']]
            near(v['BA'],fmean(seedBA));near(v['MSE'],fmean(e['MSE']for e in sub))
            scores[a]=v['BA']
            reqs=[e for r in sub for e in r['events']]
            summary.append(dict(dataset=ds,arm=a,n=3,BA=v['BA'],MSE=v['MSE'],seed_BA=seedBA,attempts=len(reqs),
                rise=sum(e['reason']=='rise'for e in reqs),positive=sum(e['gain']>0 for e in reqs),
                fallback=v['deadlines'],kept=v['accepted'],cost=v['all_extra'],h=reqs[0]['h'],u1=reqs[0]['raw_cost'],u2=reqs[1]['raw_cost']))
            current=next(x for x in agg if x['mode']=='fixed' and x['split']=='check' and x['dataset']==ds and x['arm']==a)
            behind[a]=current['BA']
        comp.append(dict(dataset=ds,**scores,lead=scores['ema_R']-max(scores['periodic'],scores['random'])))
        ver.append(dict(dataset=ds,**behind,lead=behind['ema_R']-max(behind['periodic'],behind['random'])))
    assert sum(x['gain']<0 for x in out)==38 and sum(x['gain']>0 for x in out)==52
    assert Counter(e['reason']for e in out)==Counter(rise=27,deadline=3,periodic=30,random=30)
    assert all(q['lead']>0 for q in comp) and sum(q['lead']>0 for q in ver)==1
    assert [len(e['margins']) for e in load(D/'results/screen.json')]==[16,16,2,1]
    data=dict(cases=cases,overview=comp,summary=summary,confirm=ver,threshold=H)
    s=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    put(R/'fixed_dev_edits.csv','\ufeff'+as_csv(out))
    put(R/'fixed_dev_scores.csv','\ufeff'+as_csv(cards))
    html=(F/'template.html').read_text().replace('<!--FIXED-DATA-->',s)
    assert '<!--FIXED-DATA-->'in (F/'template.html').read_text()
    put(R/'fixed_penalty.html',html)
    print(len(cases),'verified models',len(out),'edits',len(s),'bytes of JSON',len(html),'chars HTML')
if __name__=='__main__':build()
