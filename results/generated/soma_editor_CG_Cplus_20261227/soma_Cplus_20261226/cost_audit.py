"""Paired decision sensitivity only. Never generate task scores for unobserved paths."""
from pathlib import Path
from acceptance import assess,choose
from analysis import ROOT,DIR,DATA,emit,dump,sha,read,mean
from collections import Counter
import math
OLD=ROOT.parent/'soma_CG_paired_20261226'
def main():
    history=read(DIR/'historical.json')
    cfg=read(ROOT/'engine/vendor/core/reference/configs/run.json')
    rows=[]
    for rel,h in history['hashes'].items():
        p=OLD/rel
        if p.name!='result.json':continue
        assert sha(p)==h
        r=read(p);ds=r['dataset'];d=math.prod(cfg['datasets'][ds]['shape'])
        for method in ('C_ema','C_periodic','C_random'):
            u=r['policies'][method]
            raw=p.parent/(u['run']+'.json')
            assert sha(raw)==read(p.parent/'locked_paths.json')[method]['sha']
            z=read(raw)
            for i,e in enumerate(z['events']):
                options=e['candidates']
                op=choose({k:g['nomination']for k,g in options.items()})
                assert op==e['nominees']['C']
                if op is None:continue
                v=options[op];a=e['losses']
                assert math.isclose(v['cost'],.00016*(v['after']['L']-e['before']['L'])/2048)
                tests={n:assess(v['nomination'],v['confirm'],v['cost']*q,a['null'],a[op],d,cfg['model']['sigma'])
                    for n,q in [('free',0.),('half',.5),('original',1.),('twice',2.)]}
                x=tests['original']
                assert x['C']==(u['outcomes'][i]!='null')==v['legacy']['passes']
                gain=None
                if method=='C_ema' and i==0:gain=r['forks']['by_arm'][op]['gain']
                rows.append(dict(dataset=ds,source=r['source'],case=r['case'],seed=r['seed'],method=method,request=i+1,t=e['request'],candidate=op,
                  P3=v['cost'],raw=x['margin_C']+v['cost'],penalized=x['margin_C'],repr_margin=x['check'],
                  C_0=int(tests['free']['C']),C_half=int(tests['half']['C']),C=int(x['C']),C_double=int(tests['twice']['C']),
                  Cplus=int(x['Cplus']),delta_rec=a['null']['rec']-a[op]['rec'],delta_kl=a['null']['kl']-a[op]['kl'],
                  delta_J=v['confirm']['J']['delta'],delta_mse=x['edit_mse']-x['base_mse'],cap=x['budget'],reason=x['reason'],
                  first_candidate_vs_warm=gain if method=='C_ema'and i==0 else None))
    stats=[]
    for ds in DATA:
        for method in ['C_ema','C_periodic','C_random']:
            for first in [True,False]:
                a=[r for r in rows if r['method']==method and r['dataset']==ds and (not first or r['request']==1)]
                v={name:sum(r[name] for r in a)for name in ('C_0','C_half','C','C_double','Cplus')}
                changes={name+'_changed':sum(r[name]!=r['C'] for r in a)for name in ('C_0','C_half','C_double','Cplus')}
                stats.append(dict(dataset=ds,policy=method,first=first,n=len(a),**v,**changes))
    emit('cost_decisions',rows);emit('cost_summary',stats)
    dump(DIR/'cost_summary.json',stats)
    for y in stats:
        if y['policy']=='C_ema':print(y['dataset'], 'first' if y['first']else 'all',*[y[k]for k in ('n','C_0','C_half','C','C_double','Cplus','C_0_changed')])
if __name__=='__main__':main()
