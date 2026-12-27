"""Exploratory decomposition after all policies were locked and scored. Not a new primary endpoint."""
from analysis8 import *
def describe(d):
    if len(d['shared'])!=12:return dict(chain=[],v6_intervals=[])
    rows=[];intervals=[]
    for v,a in product(versions,methods):
        g=exact(d['groups'],dataset='macro',arm=a,version=v)
        checks=by(d['applications'],arm=a,version=v)
        opportunities=by(checks,inside=1)
        events=by(d['events'],arm=a,version=v)
        chosen=by(opportunities,accepted=1)
        assert len(events)==120 and len(checks)==g['N']
        assert len(chosen)==g['accepted_in_window']==total(events,'accepted')
        assert len(opportunities)==g['checks_in_window']
        gains=[r['paired_gain'] for r in chosen]
        rows.append(dict(version=v,arm=a,requests=g['N'],hits=len(opportunities),accepted=len(chosen),positive=sum(x>1e-9 for x in gains),
            neg=sum(x<-1.e-9 for x in gains),over01=sum(x>=.1 for x in gains),over05=sum(x>=.5 for x in gains),
            offwindow_positive=total(checks,'positive')-total(chosen,'positive'),
            macro_all_requests=g['ba_gain'],macro_window_gain=g['gain'],gap=g['gap'],avg_dim=av(checks,'dim'),avg_K=av(checks,'K'),
            K3=len(by(checks,K=3)),dim9=len(by(checks,dim=9)),search_seconds=g['wall'],extra_seconds=g['guard_seconds']))
    report('chain',rows)
    return dict(chain=rows)
