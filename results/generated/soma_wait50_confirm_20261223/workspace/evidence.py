"""Supplementary, read-only analyses after all 12 seeds completed. Never changes the primary outcome."""
from pathlib import Path
import csv,math,json
from statistics import fmean,median
from collections import Counter
from analysis_wait import DS,interval,wtl,split,PLAN
from summarize_new import ROOT,R,table
from verify_analysis import rows,equal,read
def extra(d):
    assert d['n']==12
    # Re-aggregate from exported switch windows, without using precomputed BA deltas.
    ev=rows('events')
    assert len(ev)==1920
    results=[];data=[]
    for (seed,),g in split(ev,'seed').items():
        bycell=split(g,'dataset','case','clock')
        def metric(arm,sets):
            return fmean(fmean(float(r['ba'])for r in bycell[ds,ca,arm])for ds in sets for ca in PLAN['main'])
        for tag,sets in [('all',DS),('images',DS[1:])]+[(ds,[ds]) for ds in DS]:
            metrics={arm:metric(arm,sets)for arm in ('ema50','ema100','period50','random50')}
            results.append(dict(scope=tag,seed=seed,**metrics,delta=metrics['ema50']-metrics['ema100']))
    for (scope,),g in split(results,'scope').items():
        zs=[x['delta'] for x in g]
        assert len(zs)==12
        averages={k:fmean(x[k]for x in g) for k in ('ema50','ema100','period50','random50','delta')}
        w,t,l=wtl(zs)
        vs2=sum(x['ema50']>max(x['period50'],x['random50'])+1e-8 for x in g)
        data.append(dict(scope=scope,**averages,wins=w,ties=t,losses=l,beats_both=vs2))
        if scope=='all':
            for k,v in averages.items():equal(v,d['mean'][k])
            for r in g:equal(r['delta'],next(x['delta']for x in d['detail'] if str(x['seed'])==r['seed']))
        if scope=='images':img=interval(zs)
    table('scope_summary',data);table('scope_by_seed',results)
    q=split(ev,'source','seed','case','stage')
    assert len(q)==240
    lags=[];ctr=Counter()
    for key,g in q.items():
        m={r['clock']:r for r in g}
        a,b=m['ema50'],m['ema100']
        for wait in ('50','100'):
            assert len({m[arm+wait]['N']for arm in ('ema','period','random')})==1
        if a['request'] and b['request']:
            lags.append(int(b['request'])-int(a['request']))
            ctr[a['deployed'],b['deployed']]+=1
    alarm=[r for r in rows('alarm_windows') if r['dataset']=='cifar' and r['case']=='gradual']
    cifar=[r for r in ev if r['dataset']=='cifar' and r['case']=='gradual' and r['clock']in ('ema50','ema100')]
    qrs=[float(line.split()[-1]) for p in (ROOT/'logs').glob('trial_*.log') for line in p.read_text().splitlines() if line.startswith('ridge_check ')]
    rec=[read(p)for p in (ROOT/'runs').glob('*/*/trial/*/record.json')]
    checks=[r[k]['grow']['linear']for r in rec for k in ['early','late']]
    assert len(qrs)==len(checks) and all(math.isfinite(v) and v < 1.e-8 for v in qrs)
    assert all(math.isfinite(x) for v in checks for x in v['edit']+v['null']+[v['delta'],v['se']])
    gap=min(abs(r['late']['grow']['linear']['delta']-r['late']['grow']['linear']['se'])for r in rec)
    assert gap>4*max(qrs)
    return dict(scope={x['scope']:x for x in data},img=img,qr_count=len(qrs),qr_max=max(qrs),min_margin=gap,
                cifar_hits=sum(int(x['hit'])for x in alarm),cifar_windows=len(alarm),cifar_no_requests=not any(int(x['N']) for x in cifar),
                lag_median=median(lags),lag_wtl=wtl(lags),both=len(lags),both_accepted=ctr['1','1'],
                snapshots=len(rec),branch_updates=sum(r['updates']for r in rec),base_updates=sum(read(p)['trained_updates']for p in (ROOT/'runs').glob('*/ready.json')))
