"""Isolate the effect of the positive gate with identical up100 triggering."""
import csv, math, json, statistics
from pathlib import Path
from evidence import R, BASE, PLAN, NETS, DOM, e, sha, load, csvfile, OLDSEEDS, families, fmean
def comparison():
    src=list(csv.DictReader((R/'trajectories.csv').open(encoding='utf-8-sig')))
    raw=[]
    for row in src:
        sample=row['sample']
        if sample=='fresh' or row['rule']!='up100' or float(row['lambda_P3'])!=.00016:continue
        ds,f,seed,a=row['dataset'],row['source'],int(row['seed']),row['method']
        name='dev' if sample=='dev' else 'check'
        path=BASE/'core/results'/name/(f+'_'+str(seed)+'_d4')
        meta=load(path/'complete.json')
        assert meta['stamp']==sha(BASE/'core/registry.json')
        z=path/(a+'.json');q=path/('probe_'+a+'.json')
        x=load(z);probe=load(q)
        assert sha(q)==meta['probes'][a] and probe['raw_sha']==sha(z) and x['model']==probe['model']
        assert e.digestcheck(x,probe)
        new=load(BASE.parent/row['path'])
        assert new['init']==x['init'] and new['order']==x['order'] and new['model']==row['model']
        events=x['edits'];fresh=new['edits']
        assert all(y['cut']==0 and bool(y['grow'])==(y['net_before_penalty']>0)for y in events)
        if a=='ema_R':
            assert [u[0]for u in e.decisions(x['rows'],'up',100)]==[y['t']for y in events]
        else:
            assert [y['t']for y in events]==e.sched(len(events),a,seed,f)
        changed=None
        for j,(before,after) in enumerate(zip(events,fresh)):
            assert e.clean(before)==e.clean(after)
            if bool(before['grow'])!=bool(after['grow']):
                assert before['grow'] and (0<before['net_before_penalty']<=before['unit_cost']*.00016)
                changed=j;break
        if changed is None:
            assert len(events)==len(fresh) and x['model']==new['model'] and probe['BA']==float(row['BA'])
        first={} if changed is None else events[changed]
        raw.append(dict(sample=sample,dataset=ds,family=f,seed=seed,method=a,before=probe['BA'],after=float(row['BA']),
            delta=float(row['BA'])-probe['BA'],accepted_before=sum(y['grow']for y in events),accepted_after=int(row['accepted']),
            diverged=int(changed is not None),step=first.get('t',''),gain=first.get('net_before_penalty',''),
            cost=first['unit_cost']*.00016 if first else ''))
    data=[]
    for s,ids in [('dev',PLAN['dev']),('used',OLDSEEDS)]:
        for ds in DOM:
            w=[v for v in raw if v['sample']==s and v['dataset']==ds]
            if not w:continue
            for a in NETS:
                k=[v for v in w if v['method']==a]
                assert len(k)==len(ids)*len(families(ds))
                avg=lambda col:fmean(v[col] for v in k)
                total=lambda col:sum(v[col]for v in k)
                data.append(dict(sample=s,dataset=ds,arm=a,before=avg('before'),after=avg('after'),delta=avg('delta'),
                    accepted_before=total('accepted_before'),accepted_after=total('accepted_after'),
                    changed=total('diverged'),n=len(k)))
    csvfile('penalty_effect',data)
    csvfile('branch_changes',raw)
    return data
if __name__=='__main__':
    for row in comparison():
        print(row['sample'],row['dataset'],row['arm'],round(row['delta'],3),row['changed'],'/',row['n'])

