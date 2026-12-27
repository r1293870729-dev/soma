"""Independent recomputation from measured rows. No task data or boundary labels are inputs."""
from statistics import fmean,median
import math,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def verify(base,current,source,requests):
    cut=json.loads((ROOT/'engine'/'prior'/f'thresholds_{source}.json').read_text())['cut']['g']
    cfg=json.loads((ROOT/'engine/plans/analysis.json').read_text())
    assert cfg['quantile']==.8 and cfg['h']==6.961766684440559
    g=[a['g']for a in base['rows']];r=[v['R']for v in current['rows']]
    g10={t:(g[t-1]+g[t-11])/2 for t in range(20,2601,10)}
    alarms=[];live=True;okfrom=0;prev=False;chosen=[];occupied=set();eligible=[];samples={}
    for t in range(520,2601,10):
        lim=max(cut,sorted(g10[i]for i in range(t-110,t-10,10))[7])
        low=g10[t]<lim
        if t>=610 and low and prev:eligible.append(t)
        prev=low;samples[t]=(g10[t],lim)
        hist=[fmean(r[h:h+10]) for h in range(t-220,t-20,10)]
        x,y=fmean(r[t-20:t-10]),fmean(r[t-10:t])
        center=median(hist);scale=max(1e-6,1.4826*median(abs(v-center)for v in hist))
        shock=max(min(x,y)-center,center-max(x,y))/scale
        if shock<=cfg['h']:live=True
        elif live and t>=okfrom and 610<=t<=2500:
            live=False;okfrom=t+320
            alarms.append(dict(start=t,score=shock,direction='up' if x>center else 'down',grad_lower_bound=cut))
    assert eligible==base['clock']['eligible']
    assert len(current['clock']['alerts'])==len(alarms)
    for alarm,c in zip(alarms,current['clock']['alerts']):
        t=alarm['start'];assert t==c['start'] and c['direction']==alarm['direction'] and math.isclose(c['score'],alarm['score'],abs_tol=1e-10)
        k=next((z for z in eligible if t+50<=z<=t+150 and (z>1600)not in occupied),None)
        alarm.update(request=k,lag=k-t if k else None,grad=samples[k][0]if k else None,limit=samples[k][1]if k else None)
        if k:occupied.add(k>1600);chosen.append(k)
    assert chosen==requests
    return alarms
