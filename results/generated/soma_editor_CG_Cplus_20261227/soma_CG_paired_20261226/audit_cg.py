"""Verify files, independent candidate rules, clocks, probe outputs and budgets. Stdlib only."""
from pathlib import Path
import math,json,hashlib,os,sys,itertools,statistics,time
from statistics import fmean as mean
from clocks import G,online,edges
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check_hash(obj):
    h=hashlib.sha256()
    def walk(v):
        if isinstance(v,dict):
            for k in sorted(v,key=str):h.update(str(k).encode());walk(v[k])
        elif isinstance(v,list):
            for z in v:walk(z)
        else:h.update(repr(v).encode())
    walk(obj);return h.hexdigest()
P=read(ROOT/'plan.json')
T=('ema','periodic','random')
RULES=('C','G')
SETTINGS=['plain']+[w+g+'_'+j for w in ('','warm_')for g in RULES for j in T]
def equal(x,y):assert math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-10),(x,y)
def stepcheck(r):
    candidates=r['candidates'];rank={};valid=[];can={}
    for key,x in candidates.items():
        h=x['nomination'];g=x['confirm']
        assert key in P['ops']
        for bank in (h,g):
            for v in bank.values():
                equal(v['delta'],mean(v['blocks']));equal(v['se'],statistics.stdev(v['blocks'])/math.sqrt(8))
        equal(g['J']['delta'],r['losses']['null']['J']-r['losses'][key]['J'])
        equal(x['cost'],0.00016*(x['after']['L']-r['before']['L'])/2048)
        rank[key]=h['repr']['delta']-h['repr']['se']
        if h['J']['delta']+h['J']['se']>=0:valid.append(key)
        can[key]=(g['repr']['delta']-g['repr']['se']>0 and g['J']['delta']-x['cost']+g['J']['se']>=0)
        assert x['legacy']['passes']==can[key]
    for k,pool in [('C',list(rank)),('G',valid)]:
        slot=max(pool,key=rank.get,default=None)
        assert slot==r['nominees'][k]
        assert r['decision'][k]==(slot if can.get(slot,False)else 'null')
    assert r['confirmed_at']==r['request']+100 and r['updates']==120*(len(candidates)+1)
def verify_file(p,force=False):
    root=p.parent;cache=root/'audited.json';seal=read(ROOT/'policy_lock.json')
    if cache.exists()and not force:
        done=read(cache)
        if done.get('stamp')==p.stat().st_mtime_ns and done.get('lock')==check_hash(seal):return done
    r=read(p);f,s=r['source'],r['seed']
    assert r['lock']==check_hash(seal)
    assert r['edges']==edges(s)and r['case']in P['main']and f in P['sources']and s in P['seeds']
    assert set(r['policies'])==set(r['scored'])==set(SETTINGS)
    m=read(root.parent/'prefix600.json')
    assert m['state']==r['prefix']and m['sha']==sha(root.parent/'prefix600.pt')and m['core']==seal['core']
    assert r['device']==('cpu' if r['dataset']=='controlled' else 'mps')
    hashes=read(root/'locked_paths.json');proof=read(root/'locked_forks.json')
    runs={};ref=None
    for name in SETTINGS:
        v=r['policies'][name];path=v['run']
        assert hashes[name]['path']==path
        if path not in runs:
            assert hashes[name]['sha']==sha(root/(path+'.json'))
            assert hashes[name]['model']==sha(root/(path+'.pt'))==v['model_sha']
            x=read(root/(path+'.json'));runs[path]=x
            if name=='plain':ref=x['rows']
            a=x['rows']
            assert len(a)==3000 and all(z['order']==q['order']and z['t']==q['t'] for z,q in zip(a,ref))
            assert all((z['R']is None if z['t']<=20 else math.isfinite(z['R']))for z in a)
            for e in x['events']:stepcheck(e)
        x=runs[path]
        assert v['requests']==x['requests'] and v['updates']==3000+v['extra']
        if name=='plain':assert v['requests']==[]and v['extra']==0
        elif name.startswith('warm_'):
            assert v['accepted']==0 and v['extra']==20*len(v['requests'])
            assert v['requests']==r['policies'][name[5:]]['requests']
            if r['policies'][name[5:]]['accepted']==0:assert r['scored'][name]==r['scored'][name[5:]]
        else:
            gate,method=name.split('_')
            assert v['outcomes']==[e['decision'][gate]for e in x['events']]
            assert v['accepted']==sum(z!='null'for z in v['outcomes'])
            assert v['extra']==sum(e['updates']-100 for e in x['events'])
            assert len(v['requests'])==len(v['outcomes'])
            if method=='ema':
                trace=[dict(t=y['t'],g=y['g'],R=z['R'])for z,y in zip(x['rows'],ref)]
                assert v['requests']==online(trace,f,s)['requests']['ema50']
                for t in v['requests']:
                    assert t==online(trace[:t],f,s)['requests']['ema50'][-1]
                    assert t not in online(trace[:t-1],f,s)['requests']['ema50']
        sc=r['scored'][name];a=sc['samples']
        assert [x['t']for x in a]==[t+q-1 for t in r['edges'] for q in P['horizons']]+[3000]
        for y in a:
            assert all(0<=v<=100 for v in y['tasks'].values())
            equal(y['mean_ba'],mean(y['tasks'].values()))
        equal(sc['primary'],mean(z['mean_ba']for z in a[:-1]));equal(sc['final'],a[-1]['mean_ba'])
        for j in (0,1):equal(sc['changes'][j],mean(z['mean_ba']for z in a[j*11:(j+1)*11]))
    assert len(runs)==r['unique']
    for g in RULES:
        n=len(r['policies'][g+'_ema']['requests'])
        grid=runs['plain']['clock']['eligible']
        a,b=G.matches(grid,n,f,s)
        for k,ref0 in zip(T[1:],(a,b)):
            tt=r['policies'][g+'_'+k]['requests']
            assert len(tt)==n and set(tt)<=set(grid)
            if n!=2 or ref0[1]-ref0[0]>100:assert tt==ref0
            else:assert tt[1]-tt[0]>100 and [G.block(t)for t in tt]==[0,1]
    fs=r['forks']['by_arm']
    if not r['policies']['C_ema']['requests']:
        assert not fs and not proof['branches']and len(runs)==1
    else:
        a,b=[runs[r['policies'][k+'_ema']['run']]['events'][0]for k in RULES]
        assert a==b and proof['parent']==a['parent']and proof['decisions']==a['decision']
        assert set(fs)==set(proof['branches'])=={'null',*a['candidates'],*proof['alternatives']}
        for k,w in proof['alternatives'].items():
            assert w['id']!=a['candidates'][k[4:]]['proposal']['id']and w in a['proposals']['valid']
        for k,v in fs.items():
            assert [q['offset']for q in v['measurements']]==P['diagnostic_offsets']
            for x in v['measurements']:
                assert set(x['tasks'])==set(r['forks']['tasks'])
                equal(mean(x['tasks'].values()),x['ba'])
                fp=root/'forks'/f"{k}_{x['offset']}.pt"
                assert proof['branches'][k]['files'][str(x['offset'])]==sha(fp)
            equal(v['ba'],mean(q['ba']for q in v['measurements']))
            equal(v['gain'],v['ba']-fs['null']['ba'])
    z=dict(stamp=p.stat().st_mtime_ns,lock=r['lock'],sha=sha(p),paths=r['unique'],scores=13*23,
           fork_scores=len(fs)*5,checks=sum(len(u['events'])for u in runs.values()),verified=time.time())
    tmp=cache.with_suffix('.tmp'+str(os.getpid()));tmp.write_text(json.dumps(z));tmp.replace(cache)
    return z
if __name__=='__main__':
    files=sorted((ROOT/'runs').glob('*/*/*/result.json'))
    for p in files:print(p.relative_to(ROOT),verify_file(p,True)['sha'][:14])
    print('Verified',len(files))
