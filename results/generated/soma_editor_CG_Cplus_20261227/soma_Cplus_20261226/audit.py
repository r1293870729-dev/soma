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
RULES=('C','Cplus')
SETTINGS=['plain']+[w+g+'_'+j for w in ('','warm_')for g in RULES for j in T]
def equal(x,y):assert math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-10),(x,y)
def stepcheck(r,dataset):
    candidates=r['candidates'];rank={};can={};extra={}
    for key,x in candidates.items():
        h=x['nomination'];g=x['confirm']
        assert key in P['ops']
        for bank in (h,g):
            for v in bank.values():
                equal(v['delta'],mean(v['blocks']));equal(v['se'],statistics.stdev(v['blocks'])/math.sqrt(8))
        equal(g['J']['delta'],r['losses']['null']['J']-r['losses'][key]['J'])
        equal(x['cost'],0.00016*(x['after']['L']-r['before']['L'])/2048)
        rank[key]=h['repr']['delta']-h['repr']['se']

        can[key]=(g['repr']['delta']-g['repr']['se']>0 and g['J']['delta']-x['cost']+g['J']['se']>=0)
        assert x['legacy']['passes']==can[key]
        dim={'controlled':64,'cifar':3072,'dsprites':4096,'shapes3d':12288}[dataset]
        stock=r['losses']['null'];test=r['losses'][key]
        margin=g['J']['delta']-x['cost']+g['J']['se']
        rep=g['repr']['delta']-g['repr']['se']
        cap=statistics.stdev(stock['blocks'])/math.sqrt(8)
        ceiling=dim*50*stock['mse']*min(1.,max(0.,min(rep,rank[key])))
        charge=dim*50*(test['mse']-stock['mse'])
        benefit=min(cap,ceiling)
        extra[key]=can[key] or (min(rep,rank[key])>0 and max(-margin,charge)<=benefit)
        assert extra[key]==x['assessment']['Cplus'] and can[key]==x['assessment']['C']
        assert x['assessment']['rescued']==(extra[key] and not can[key])
        for lab,num in [('budget',benefit),('mse_cost',charge),('margin_C',margin),('margin_plus',margin+benefit)]:
            equal(num,x['assessment'][lab])
    assert r['seal']==check_hash([{key:x['nomination']for key,x in candidates.items()},r['nominees']])
    for k,ok in [('C',can),('Cplus',extra)]:
        pool=list(rank)
        slot=max(pool,key=rank.get,default=None)
        assert slot==r['nominees'][k]
        assert r['decision'][k]==(slot if ok.get(slot,False)else 'null')
    assert r['confirmed_at']==r['request']+100 and r['updates']==120*(len(candidates)+1)
def verify_file(p,force=False):
    root=p.parent;cache=root/'audited.json';seal=read(ROOT/'policy_lock.json')
    if cache.exists()and not force:
        done=read(cache)
        if done.get('sha')==sha(p) and done.get('stamp')==p.stat().st_mtime_ns and done.get('lock')==check_hash(seal):return done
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
            for e in x['events']:stepcheck(e,r['dataset'])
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
        errs=[mean(y['mse']for y in x['rows'][t-1:t+499])for t in r['edges']]
        equal(mean(errs),v['raw_mse'])
        for u,b in zip(errs,v['mse_by_change']):equal(u,b)
        assert r['scored'][path]==r['scored'][name]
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
    import clock_check
    for g in RULES:
        v=r['policies'][g+'_ema']
        clock_check.verify(runs['plain'],runs[v['run']],f,v['requests'])
    for k in T:
        a,b=[r['policies'][g+'_'+k]for g in RULES]
        if k=='ema':assert a['requests'][:1]==b['requests'][:1]
        if a['requests'] and b['requests'] and a['requests'][0]==b['requests'][0]:
            assert runs[a['run']]['events'][0]==runs[b['run']]['events'][0]
        if a['requests']==b['requests'] and a['outcomes']==b['outcomes']:
            assert a['run']==b['run'] or r['scored']['C_'+k]==r['scored']['Cplus_'+k]
    assert proof['branches']=={}
    z=dict(stamp=p.stat().st_mtime_ns,lock=r['lock'],sha=sha(p),paths=r['unique'],scores=len(SETTINGS)*23,
        checks=sum(len(u['events'])for u in runs.values()),verified=time.time())
    tmp=cache.with_suffix('.tmp'+str(os.getpid()));tmp.write_text(json.dumps(z));tmp.replace(cache)
    return z
if __name__=='__main__':
    files=sorted((ROOT/'runs').glob('*/*/*/result.json'))
    for p in files:print(p.relative_to(ROOT),verify_file(p,True)['sha'][:14])
    print('Verified',len(files))
