"""Post-hoc, read only. No signal re-selection or counterfactual policies."""
from audit_selected import D, R, p, dslist, load, detect, table, fmean, H, statistics
def export():
    summary=[]; series=[]
    for ds,families in dslist.items():
        for f in families:
            for seed in p['confirm']:
                raw=load(D/'core/results/check'/f'{f}_{seed}_d4/ema_R.json')
                rows=raw['rows']
                for stage,edge in enumerate(p['layouts'][str(seed)],1):
                    x=[]; scores=[]
                    for rel in range(-100,100):
                        t=edge+rel
                        r=rows[t-1]['R']
                        s=detect(rows[:t])['score'] if t%10==0 else None
                        x.append(r)
                        if s is not None and rel>=0:scores.append(s)
                        if ds=='cifar':
                            series.append(dict(seed=seed,switch=stage,edge=edge,t=t,rel=rel,R=r,S=s,H=H,
                                alarm=int(any(e['alarm']==t for e in raw['edits']))))
                    assert len(scores)==10
                    pre=fmean(x[:100]);post=fmean(x[100:])
                    summary.append(dict(dataset=ds,family=f,seed=seed,switch=stage,edge=edge,
                        pre_R=pre,post_R=post,change_R=post-pre,peak_up_score=max(scores),threshold=H,
                        actual_alarms=sum(0<=e['alarm']-edge<100 for e in raw['edits'])))
    table('switch_direction',summary);table('cifar_windows',series)
    for j in [1,2]:
        v=[r for r in summary if r['dataset']=='cifar'and r['switch']==j]
        print(j,len(v),sum(r['change_R']>0 for r in v),fmean(r['pre_R']for r in v),fmean(r['post_R']for r in v),min(r['peak_up_score']for r in v),max(r['peak_up_score']for r in v),sum(q['actual_alarms']for q in v))
    assert len(series)==4800 and len(summary)==120
if __name__=='__main__':export()
