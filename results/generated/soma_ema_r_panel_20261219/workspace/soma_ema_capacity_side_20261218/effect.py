"""Same-snapshot extra gain, per seed. Do not count repeated requests as replications."""
from summary import *
def run():
    rows=list(csv.DictReader((here/'native_summary.csv').open(encoding='utf-8-sig')))
    perseed=[];stats=[]
    for kind in ('standard1','directed1','directed2','directed4','mse_selected'):
        frame=[]
        for s in seeds:
            record=dict(candidate=kind,seed=s)
            for arm in arms:
                sub=[x for x in rows if x['arm']==arm and int(x['seed'])==s]
                assert len(sub)==4
                record[arm]=fmean(float(z['same'])-float(z[kind]) for z in sub)
            frame.append(record)
        perseed+=frame
        gain={a:[z[a] for z in frame] for a in arms}
        item={'candidate':kind}
        for a in arms:
            baseline=fmean(float(x['same']) for x in rows if x['arm']==a)
            item[a+'_gain']=fmean(gain[a])
            item[a+'_relative_pct']=100*fmean(gain[a])/baseline
            item[a+'_positive_seeds']=sum(v>0 for v in gain[a])
        for b in arms[1:]:
            item[b+'_EMA_larger_gain_seeds']=sum(x>y for x,y in zip(gain['ema_R'],gain[b]))
        print(kind,[round(item[a+'_gain']*1e6,4) for a in arms],list(item.values())[-2:])
        stats.append(item)
    save('native_effects',stats);save('native_effects_seed',perseed)
if __name__=='__main__':run()
