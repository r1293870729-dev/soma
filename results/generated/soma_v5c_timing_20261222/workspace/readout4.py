"""Outcome-only phase; no metric can change an inspection."""
from branch4 import *
class Probe:
    def __init__(self,d):
        self.d=d
        self.pools={j:d.probe(j) for j in (range(4)if d.ds=='controlled'else range(3))}
        roles={r:set(i for p in self.pools.values()for i in p[r]['ids']) for r in st.ROLES}
        for a,i in roles.items():
            for b,j in roles.items():
                if a!=b:assert i.isdisjoint(j)
        self.poolhash={r:digest(sorted(ids))for r,ids in roles.items()}
        self.info=[];self.cache={}
    def score(self,p,t):
        stamp=digest(p);stage=1+self.d.phase(t);key=(stamp,stage)
        if key in self.cache:return self.cache[key]
        m=SOMA.unpack(p).eval().to(self.d.dev)
        tasks={};features={}
        for name,j,col,n in self.d.defs:
            if j+1>stage:continue
            b=3 if name=='S3_branch'else j
            pool=self.pools[b]
            if b not in features:
                features[b]={}
                with torch.no_grad():
                    for r in st.ROLES:
                        parts=[]
                        for v in pool[r]['x'].split(128):
                            c,_,a,_=m.encode(v.to(self.d.dev));parts.append(torch.cat([c,a],1).cpu())
                        features[b][r]=torch.cat(parts).double()
            result=head(features[b],pool,col,n)
            tasks[name]=result['BA']
            self.info.append(dict(stamp=stamp,t=t,task=name,**result))
        self.cache[key]=dict(t=t,tasks=tasks,model=stamp,K=len(m.nids),dc=len(m.cids))
        return self.cache[key]
def read_probe(d):
    folder=d.folder/'branches';path=folder/'probe.json';complete=folder/'complete.json'
    stamp=dict(source=sha(ROOT/'readout4.py'),complete=sha(complete))
    if path.exists():assert read(path)['stamp']==stamp;return
    assert read(complete)['stamp']['signature']==armhash()
    start=epoch_clock();ro=Probe(d);base={};branches={}
    for t in sorted(marks(d)|{3000}):
        base[t]=ro.score(fileload(d.folder/f'points/{t}.pt'),t)
    assert len(base)==29
    for step in read(complete)['times']:
        home=folder/str(step);rec=read(home/'record.json')
        if not rec['accepted']:continue
        assert rec['follow']['matched']
        pts=rec['follow']['steps'];branches[step]={a:{} for a in ('edit','null')}
        for k in ('edit','null'):
            for p in pts:branches[step][k][p]=ro.score(fileload(home/f'{k}_{p}.pt'),p)
    assert all(len(v['tasks'])==sum(j<=d.phase(t)for _,j,_,_ in d.defs)for t,v in base.items())
    save(path,dict(stamp=stamp,pool=ro.poolhash,parent=base,arms=branches,records=ro.info,seconds=epoch_clock()-start))
    print('probes',d.name,len(ro.info),round(epoch_clock()-start),flush=True)
def batch(kind):
    for s in P['eval']:
        for f in P['families']:
            if kind not in (f,'cpu' if family(f)=='controlled'else 'gpu'):continue
            folder=ROOT/'runs'/label(f,s)
            while not (folder/'branches/complete.json').exists():
                if (folder/'branch_error.json').exists():raise RuntimeError('branch failed')
                time.sleep(10)
            d=Source(f,s);read_probe(d);del d;gc.collect()
            if device(f)=='mps':torch.mps.empty_cache()
if __name__=='__main__':batch(sys.argv[1])

