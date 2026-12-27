"""Real switches are linked only after request times are frozen."""
from analysis8 import *
windows=[50,100,150,200,300,500]
def inference_clock(d):
    out=[]
    for control in ['periodic','random']:
        diff=[]
        for s in P['eval']:
            def estimate(arm):
                return mean(av(by(d,seed=s,dataset=ds,arm=arm),'h500')for ds in datasets)
            diff.append(estimate('ema')-estimate(control))
        n=len(diff);u=mean(diff)
        dist=sorted(sum(diff[t]for t in row)/n for row in draws(n))
        pv=sum(abs(sum(a*b for a,b in zip(diff,sigs))/n)>=abs(u)-1.e-12 for sigs in product((-1,1),repeat=n))/2**n
        cnt=Counter(map(signed,diff))
        out.append(dict(against=control,advantage=u,lower=quant(dist,.025),upper=quant(dist,.975),
            win=cnt[1],tie=cnt[0],loss=cnt[-1],p=pv))
    x=0.
    for j,r in enumerate(sorted(out,key=lambda z:z['p'])):
        x=max(x,min(1.,(2-j)*r['p']));r['holm']=x
    return out
def timing(d):
    rows=[];rollup=[];full=len(d['shared'])==12
    for c in d['cases']:
        for j,tau in enumerate(c['edges']):
            for a,ts in c['requests'].items():
                def first(v,start):return min((i-start for i in v if start<=i<start+500),default=500)
                u=first(ts,tau)
                starts=[v['start'] for v in c['alerts']]
                extra={}
                if full:
                    alt=[first(ts,z['edges'][j]) for z in d['cases'] if z['source']==c['source']and z['seed']!=c['seed']]
                    assert len(alt)==11
                    extra={'placebo':mean(100*(v<500) for v in alt),'other_delay':mean(alt)}
                rows.append(dict(**sub(c['dataset'],c['source'],c['seed']),stage=j+2,tau=tau,arm=a,t=tau+u if u<500 else None,
                    alarm50=100*int(first(starts,tau)<50)if a=='ema'else None,delay=u,**{'h'+str(w):100*int(u<w)for w in windows},**extra))
    for ds in [*datasets,'macro']:
        sel=[ds] if ds!='macro'else datasets
        for a in methods:
            unit=[r for r in rows if r['dataset']in sel and r['arm']==a and r['seed']in (d['shared']if ds=='macro'else d['kept'][ds])]
            if not unit:continue
            def equal(k):return mean(av(by(unit,dataset=j),k) for j in sel)
            h={'h'+str(w):equal('h'+str(w))for w in windows}
            hit=int(total(unit,'h500')/100)
            expected=exact(d['groups'],dataset=ds,arm=a,version='v5')
            assert hit==expected['checks_in_window']
            rollup.append(dict(dataset=ds,arm=a,hit=hit,windows=len(unit),N=expected['N'],delay=equal('delay'),**h,
                alarm50=equal('alarm50')if a=='ema'else None,
                placebo=equal('placebo')if full else None,other_delay=equal('other_delay')if full else None))
    if full:
        deleted=[]
        for seed in P['eval']:
            for a in methods:
                z=[x for x in rows if x['arm']==a and x['seed']!=seed]
                deleted.append(dict(omitted=seed,arm=a,h500=mean(av(by(z,dataset=k),'h500') for k in datasets)))
        report('timing_leave_one',deleted)
    contrasts=inference_clock(rows)if full else []
    for name,z in [('timing_events',rows),('timing',rollup),('timing_contrasts',contrasts)]:report(name,z)
    return dict(timing=rollup,timing_contrasts=contrasts)
if __name__=='__main__':print(timing(read('reports/metrics.json'))['timing_contrasts'])

