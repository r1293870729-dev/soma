"""Independent regeneration checks on held-out readouts and paired aggregates."""
from analysis8 import *
import itertools,collections
def check():
    integrity()
    d=read('reports/metrics.json')
    assert len(d['verify'])==60 and len(d['status'])==60 and all(t['scored']for t in d['status'])
    assert len(d['stable'])==5 and all(t['rollback']for t in d['stable'])
    assert len(d['shared'])==12 and len(d['checks'])*4==len(d['candidates'])
    assert len(d['events'])==1440 and len(d['units'])==720
    proc=collections.defaultdict(list)
    for r in d['tasks']:proc[r['name'],r['stage']].append(r)
    eventsets=collections.defaultdict(list)
    for event in d['events']:
        name=event['name'];version=event['version'];a=event['arm'];j=event['stage']
        k=version+'_'+a if a!='plain'else 'plain'
        ts=proc[name,j]
        assert sorted({r['offset']for r in ts})==[-100,-50,0,1,*range(50,501,50)]
        assert all(0<=r[k]<=100 for r in ts)
        old=[mean(r[k]for r in ts if r['offset']==t and int(r['task'][1])<j) for t in [-100,-50,0,1,*range(50,501,50)]]
        pre=max(old[:3]);g=mean(100*max(pre-y,0)/pre for y in old[3:])
        seen=mean(mean(r[k]for r in ts if r['offset']==t)for t in [1,*range(50,501,50)])
        assert near(g,event['gap'])and near(seen,event['seen'])
        if not event['accepted']:assert all(r[k]==r['plain'] for r in ts)
        eventsets[name,version,a].append(event)
    for u in d['units']:
        subdata=eventsets[u['name'],u['version'],u['arm']]
        assert len(subdata)==2
        assert all(near(av(subdata,k),u[k])for k in ['gap','seen','old','new','end'])
        ch=by(d['applications'],name=u['name'],version=u['version'],arm=u['arm'])
        assert total(ch,'accepted')==u['accepted'] and u['N']==len(ch) and u['updates']==len(ch)*100
        assert near((av(ch,'paired_gain')if ch else 0),u['ba_gain'])
    for a,tg in product(methods,versions[1:]):
        u,v=[by(d['applications'],version=z,arm=a)for z in ['v5',tg]]
        assert [(r['name'],r['t'])for r in u]==[(r['name'],r['t'])for r in v]
        assert all(y['accepted']<=x['accepted'] and (not y['accepted']or x['op']==y['op'])for x,y in zip(u,v))
    for tag,a,k in product(versions,arms,metrics):
        v=mean(av(by(d['units'],dataset=ds,version=tag,arm=a),k)for ds in datasets)
        assert near(v,exact(d['groups'],dataset='macro',version=tag,arm=a)[k])
    for row in d['contrasts']:
        g=by(d['groups'],dataset='macro')
        u,v=[exact(g,version=row[j],arm=row[l])for j,l in [('v1','a'),('v2','b')]]
        k=row['metric'];assert near(sign(k)*(u[k]-v[k]),row['advantage'])
        assert row['lower']<=row['upper'] and row['win']+row['loss']+row['tie']==12
        if row['family']!='exploratory':assert 0<row['p']<=row['holm']<=1
    for j in versions:
        means=by(d['groups'],dataset='macro',version=j)
        assert len({v['N']for v in means if v['arm']!='plain'})==1
    checks=[]
    for source in ['cpu','gpu']:
        path=ROOT/'logs'/f'trials_{source}.log'
        if not path.is_file():continue
        for line in path.read_text().splitlines():
            if line.startswith('ridge_check '):
                _,old,n,delta=line.split()
                assert (int(old),int(n)) in [(0,256),(1,512),(1,256)]
                assert math.isfinite(float(delta)) and float(delta)<1.e-8
                checks.append((int(old),float(delta)))
    copies=sum(t['accepted']for t in d['checks'])+sum(t['accepted_v5']for t in d['stable'])
    if checks:
        assert sum(1 for v,_ in checks if v==0)==sum(v for v,_ in checks)==copies
    for r in d['checks']:
        assert r['v5c']==(r['op']in ('grow','split')or r['v6'])
    assert sum(x['p'] is not None for x in d['contrasts'])==7
    for z in load_csv('reports/timing.csv'):
        rs=by(d['events'],version='v5',arm=z['arm'])
        if z['dataset']!='macro':rs=by(rs,dataset=z['dataset'])
        assert len(rs)==int(z['windows']) and sum(e['t']is not None for e in rs)==int(z['hit'])
        for h in [50,100,150,200,300,500]:
            v=mean(mean(100.*(e['t']is not None and 0<=e['t']-e['tau']<h) for e in by(rs,dataset=ds))for ds in sorted(set(r['dataset']for r in rs)))
            assert near(float(z['h'+str(h)]),v)
    for c in d['cases']:
        assert len(set(len(v)for v in c['requests'].values()))==1
        assert all(100<=v['request']-v['start']<=200 for v in c['alerts']if v['request']is not None)
    result=dict(completed_cases=len(d['cases']),scoring_calls=total(d['verify'],'probe_calls'),seeds=len(d['shared']),base_updates=sum(t['steps']for t in d['verify'])+P['stable_steps']*5,
      unique_checks=len(d['checks']),edit_candidates=len(d['candidates']),shared_followup_updates=total(d['verify'],'follow'),
      paired_events=len(d['events']),guard_evaluations=copies,independent_qr_checks=len(checks),max_error=max([q for _,q in checks],default=None),
      passed=True)
    print(json.dumps(result));save('validation.json',result)
if __name__=='__main__':check()

