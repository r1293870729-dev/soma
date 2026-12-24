"""Standalone countercheck from raw plan, score, candidate records with plain Python."""
from pathlib import Path
import csv,math,itertools,json,statistics
ROOT=Path(__file__).resolve().parent
R=ROOT/'reports'
def rows(p):
    with open(R/p,encoding='utf-8-sig',newline='')as h:return list(csv.DictReader(h))
def read(p):return json.loads(p.read_text())
arms=['ema','periodic','random']
seeds=range(122411,122423)
names=['product_fourier','mixed_harmonics','cifar','dsprites','shapes3d']
def eq(a,b):
    assert math.isclose(float(a),float(b),abs_tol=1e-9), (a,b)
def compare(z):
    d=abs(sum(z));n=len(z)
    # Paired random-sign distribution by exhaustive subsets.
    return sum(abs(sum(z)-2*sum(sub))>=d-1.e-10 for j in range(n+1)for sub in itertools.combinations(z,j))/(2**n)
def check():
    mean=statistics.fmean;records={};methods=['v5','v5c','v6']
    for s,src in itertools.product(seeds,names):
        base=ROOT/'runs'/(src+'_'+str(s))
        taus=read(base/'ready.json')['edges'];p=base/'trial'
        plan=read(p/'plan.json')['clock'];scores=read(p/'score.json')
        schedule=plan['requests']
        assert len({len(z)for z in schedule.values()})==1
        for arm in arms:
            for version in methods:
                effects=[]
                for j,tau in enumerate(taus,2):
                    ts=sorted(t for t in schedule[arm]if 0<=t-tau<500)
                    y=scores['parent'];t=min(ts,default=None);use=False
                    if ts:
                        a=read(p/str(t)/'record.json')
                        chosen=next((k['op']for k in a['trials']if k['passes']),None)
                        assert a['accepted']==chosen
                        use=chosen is not None
                        if use and (version=='v6' or version=='v5c' and chosen in ['merge','prune']):
                            guard=a['guard'];steps=[]
                            for role in ['current','anchor']:
                                g=guard[role]
                                steps.append([x-y for x,y in zip(g['null'],g['edit'])])
                            use=mean(steps[0])>0 and mean(steps[1])+statistics.stdev(steps[1])/math.sqrt(8)>=0
                    def ba(u,old):
                        source=scores['arms'][str(t)]['edit'] if use and u>=t else y
                        return mean(q for k,q in source[str(u)]['tasks'].items() if not old or int(k[1])<j)
                    ref=max(ba(tau-x,True)for x in (101,51,1))
                    times=[tau]+[tau+h-1 for h in range(50,501,50)]
                    effects.append(dict(gap=mean(max(0,ref-ba(u,True))*100/ref for u in times),
                              seen=mean(ba(u,False)for u in times),hit=100*bool(ts)))
                records[s,src,version,arm]={k:mean(r[k]for r in effects)for k in ['gap','seen','hit']}
    def aggregate(s,v,a,k):
        vals=[records[s,src,v,a][k]for src in names]
        return (sum(vals[:2])/2+sum(vals[2:]))/4
    for x in rows('groups.csv'):
        if x['arm']=='plain' or x['dataset']!='macro':continue
        for k in ('gap','seen'):eq(mean(aggregate(s,x['version'],x['arm'],k)for s in seeds),x[k])
    tests=[]
    for item in rows('contrasts.csv')+rows('timing_contrasts.csv'):
        if not item['p']:continue
        key=item.get('metric','hit')
        vector=[aggregate(s,item.get('v1','v5'),'ema',key)-aggregate(s,item.get('v2','v5'),item.get('b',item.get('against')),key)for s in seeds]
        pv=compare(vector);eq(pv,item['p']);eq((-1 if key=='gap'else 1)*mean(vector),item['advantage'])
        tests.append([item.get('family','timing'),float(item['holm']),pv])
    for group,num in [('original',4),('compression',3),('timing',2)]:
        alltests=sorted([(p,h) for f,h,p in tests if f==group])
        assert len(alltests)==num
        for j,(pv,holm)in enumerate(alltests):eq(holm,min(1,max((num-i)*u for i,(u,_)in enumerate(alltests[:j+1]))))
    print('Independently reconstructed',len(records),'trajectory outcomes and',len(tests),'paired tests.')
if __name__=='__main__':check()
