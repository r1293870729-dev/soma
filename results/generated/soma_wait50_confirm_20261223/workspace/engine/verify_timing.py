"""Cross-check the methods from raw probe scores using a second implementation."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import csv,hashlib,json,math,statistics
r=Path(__file__).resolve().parent
read=lambda p:json.loads((r/p).read_text())
def records(p):
    with open(r/p,encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def eq(a,b):
    assert abs(float(a)-float(b))<1.e-9,(a,b)
def check():
    D=read('reports/comparison.json')
    new=range(122411,122423);old=range(122311,122323)
    cfg=read('plans/timing_replication.json')
    assert sorted(new)==cfg['seeds']and sorted(old)==cfg['previous_12']
    for k,v in cfg['previous_hashes'].items():assert hashlib.sha256((r/'previous'/k).read_bytes()).hexdigest()==v
    assert len(D['groups'])==15 and len(D['paired'])==240 and len(D['costs'])==45 and len(D['tests'])==30
    grouped=defaultdict(list)
    for row in records('reports/tasks.csv'):
        if int(row['offset'])<=0:continue
        grouped[int(row['seed']),row['dataset']].append(row)
    ba={};methods=['ema','periodic','random','plain'];ds=['controlled','cifar','dsprites','shapes3d'];mean=statistics.mean
    for (s,d),rows in grouped.items():
        assert s in new
        for a in methods:
            windows=defaultdict(lambda:defaultdict(list))
            for q in rows:windows[q['source'],q['stage']][q['step']].append(float(q['plain'if a=='plain'else'v5c_'+a]))
            assert len(windows)==(4 if d=='controlled'else 2)
            assert all(len(w)==11 for w in windows.values())
            ba[s,d,a]=mean(mean(mean(vals)for vals in w.values()) for w in windows.values())
    for q in records('previous/seed_units.csv'):
        if q['version']=='v5c':ba[int(q['seed']),q['dataset'],q['arm']]=float(q['seen'])
    for s in [*old,*new]:
        for a in methods:ba[s,'macro',a]=mean(ba[s,d,a]for d in ds)
    pool={'before':old,'added':new,'pooled':[*old,*new]}
    for z in D['paired']:
        s=z['seed'];d=z['dataset']; assert s in pool[z['batch']]
        for a in methods:eq(ba[s,d,a],z[a])
        eq(z['delta_strong'],min(z['ema']-z['periodic'],z['ema']-z['random']))
    for z in D['groups']:
        u=pool[z['batch']];d=z['dataset']
        for a in methods:eq(z[a],mean(ba[s,d,a]for s in u))
        eq(z['over_best'],z['ema']-max(z['periodic'],z['random']))
    for z in D['costs']:
        assert z['updates']==100*z['N']and z['nwindows']==(10 if z['dataset']=='macro'else 4 if z['dataset']=='controlled'else 2)*len(pool[z['batch']])
        assert 0<=z['accepted']<=z['N'] and 0<=z['h500']<=100
        eq(z['seen'],mean(ba[s,z['dataset'],z['arm']]for s in pool[z['batch']]))
    for z in D['tests']:
        v=[ba[s,z['dataset'],'ema']-ba[s,z['dataset'],z['control']]for s in pool[z['batch']]]
        eq(mean(v),z['delta'])
        assert (z['wins'],z['losses'])==(sum(x>1e-9 for x in v),sum(x< -1e-9 for x in v))
        assert z['ties']+z['wins']+z['losses']==len(v)
        if z['batch']=='added':
            total=sum(v);n=len(v)
            exceed=sum(abs(total-2*sum(q))>=abs(total)-1e-10 for k in range(n+1)for q in combinations(v,k))
            eq(z['p'],exceed/(2**n))
        else:assert z['p']is None and z['holm']is None
    for macro,count in ((True,2),(False,8)):
        group=sorted((z for z in D['tests']if z['batch']=='added'and (z['dataset']=='macro')==macro),key=lambda z:z['p'])
        assert len(group)==count
        for i,z in enumerate(group):eq(z['holm'],min(1,max(u['p']*(count-j)for j,u in enumerate(group[:i+1]))))
    for d in ['macro',*ds]:
        z=next(x for x in D['groups'] if x['dataset']==d and x['batch']=='added')
        p=max(q['holm']for q in D['tests']if q['batch']=='added'and q['dataset']==d)
        assert z['passes']==(z['over_best']>0 and p<.05)
    assert (r/'reports/index.html').read_text().count('<!--TIMING-->')==0
    assert not list((r/'logs').glob('*failure.json'))and not list((r/'logs').glob('*error.json'))
    print('PASS V5-C comparison: 24 paired seeds x 5 scopes x 4 arms; exact p and Holm for both families')
if __name__=='__main__':check()
