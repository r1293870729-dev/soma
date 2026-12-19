"""All-step geometric coverage, not BA. Every archived arm is a frozen substrate.
True switches are used only after the schedules have been computed. This cannot
establish counterfactual training outcomes or downstream superiority."""
from summary import *
import sys
sys.path.insert(0,str(here.parent/'soma_ema_p3_20261218'))
import engine as e
hist=here.parent/'soma_ema_p3_20261218'
layouts=get(here.parent/'soma_ema_common_20261216'/'configs'/'plan.json')['layouts']
def calendars(trace,s,f,delay):
    ticks=[t[0] for t in e.decisions(trace,'up',delay)]
    return {'ema_R':ticks,'periodic':e.sched(len(ticks),'periodic',s,f),'random':e.sched(len(ticks),'random',s,f)}
def records():
    all_rows=[]
    def calculate(trace,s,f,ds,substrate,shifts,cohort):
        for delay in delays:
            times=calendars(trace,s,f,delay)
            assert len(set(map(len,times.values())))==1
            for horizon,span,arm in product([100,200,500],[100,200],arms):
                ticks=times[arm]
                assert all(t>=610 and t+span-1<=3000 for t in ticks)
                assert all(b-a>=320 for a,b in zip(ticks,ticks[1:]))
                # [shift,shift+horizon) and [t,t+span) in integer steps.
                hits=[sum(max(0,min(t+span,switch+horizon)-max(t,switch)) for t in ticks) for switch in shifts]
                all_rows.append(dict(group=cohort,dataset=ds,seed=s,source=f,substrate=substrate,
                   delay=delay,horizon=horizon,span=span,arm=arm,N=len(ticks),
                   active=span*len(ticks),after_first=hits[0],after_second=hits[1],
                   coverage=100*sum(hits)/(2*horizon)))
    for s,f in product(seeds,gens):
        p=here/'streams'/f'{f}_{s}';m=get(p/'manifest.json')
        assert sha(p/'trace.json')==m['trace']
        calculate(get(p/'trace.json'),s,f,'controlled','no_edit',m['edges'],'new')
    with (hist/'reports'/'trajectories.csv').open(encoding='utf-8-sig') as file:
        used=[r for r in csv.DictReader(file) if r['sample']=='used']
    assert len(used)==180
    for r in used:
        p=here.parent/r['path'];assert sha(p)==r['trajectory_sha256']
        x=get(p);f=r['source'];s=int(r['seed'])
        calculate(x['rows'],s,f,r['dataset'],r['method'],layouts[str(s)],'old')
    return all_rows
if __name__=='__main__':
    e.check_headers()
    full=records();save('coverage_rows',full)
    totals=[]
    for (g,ds),d,h,l in product(sorted(set((r['group'],r['dataset']) for r in full)),delays,[100,200,500],[100,200]):
        q=[r for r in full if (r['group'],r['dataset'],r['delay'],r['horizon'],r['span'])==(g,ds,d,h,l)]
        ids=sorted({r['seed'] for r in q})
        assert len(ids)==12
        row=dict(group=g,dataset=ds,delay=d,horizon=h,span=l,seeds=len(ids),
                 mean_active=fmean(r['active']for r in q),mean_N=fmean(r['N'] for r in q))
        x={a:[fmean(r['coverage']for r in q if r['seed']==i and r['arm']==a) for i in ids]for a in arms}
        row.update({a:fmean(v) for a,v in x.items()})
        row.update(strict_wins=sum(z>max(y,v)+1.e-9 for z,y,v in zip(*x.values())))
        totals.append(row)
        if l==200 and h==200:print(g,ds,d,round(row['mean_N'],3),[round(row[a],2)for a in arms],row['strict_wins'])
    save('coverage',totals)
