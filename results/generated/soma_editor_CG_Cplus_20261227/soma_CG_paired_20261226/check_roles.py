"""Read only the pools and labels. The training queue does not import this file."""
from shared import Source,P,ROOT,c,write
from readout4 import Probe
from diagnostic import diagnostic_probe
import gc,collections
def check(f,s):
    d=Source(f,s);d.case='gradual'
    p=Probe(d);q,_=diagnostic_probe(d,p)
    ids=set()
    missing=[]
    for pr in ((p,q)if p is not q else (p,)):
        for name,j,col,n in d.defs:
            k=3 if name=='S3_branch' else j
            for role,data in pr.pools[k].items():
                ids.update(data['ids'])
                labels=set(map(int,data['labels'][:,col]))
                if labels!=set(range(n)):missing.append([name,role,sorted(labels),n])
    if d.ds!='controlled':
        trains=set(d.a.ids[i].tobytes().hex()for j in range(3)for i in d.pool('test_train',j))
        assert ids.isdisjoint(trains)
    for t in [a+40 for a in d.edges]:
        used=list(d.anchor()[1])
        for name in ['warm','audit','eval','future']:
            used.extend(d.role(name,t if name=='warm'else t+100,256)[1])
        assert len(used)==len(set(used))==1280 and ids.isdisjoint(used)
    return dict(source=f,seed=s,dataset=d.ds,missing=missing,distinct_probe_ids=len(ids))
if __name__=='__main__':
    out=[]
    for f in P['sources']:
        for s in P['seeds']:
            out.append(check(f,s));gc.collect()
        print(f,len(out),sum(bool(r['missing'])for r in out),flush=True)
    write(ROOT/'reports'/'role_audit.json',out)
