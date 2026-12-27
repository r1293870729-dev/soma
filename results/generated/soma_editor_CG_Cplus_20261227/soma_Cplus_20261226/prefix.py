"""Cache identical unedited prefixes in rotating order before any proposals."""
from shared import *
import sys
def run(f,s,arch,n):
    require_core()
    folder=key(f,s,arch);folder.mkdir(exist_ok=True,parents=True)
    meta=folder/f'prefix{n}.json';path=folder/f'prefix{n}.pt'
    core=core_hash()
    if meta.exists():
        prev=read(meta)
        assert prev['core']==core and prev['sha']==sha(path)
        return
    assert 0<n<=600 and s in P['seeds']
    d=Source(f,s)
    assert d.edges[0]>600
    began=time.time()
    if n>128:
        prev=read(folder/'prefix128.json')
        assert prev['core']==core and prev['sha']==sha(folder/'prefix128.pt')
        tr,obs=restore(d,folder/'prefix128.pt')
        rows=prev['rows'];initial=prev['initial'];common=prev['common']
        assert c.state(tr)==prev['state']
    else:
        tr,obs=new_parent(d,arch);rows=[];initial=c.state(tr);common=fingerprint(tr)
    print('prefix start',f,s,arch,n,d.dev,flush=True)
    for t in range(len(rows)+1,n+1):
        rows.append(stream.step(d,tr,obs,t))
        if t%25==0 or t==n:
            progress(folder/'prefix_progress.json',t=t,device=d.dev,goal=n)
    assert tr.steps==n
    save_state(path,tr,obs)
    write(meta,dict(core=core,sha=sha(path),state=c.state(tr),initial=initial,
        common=common,rows=rows,seconds=time.time()-began,device=d.dev))
    print('prefix complete',f,s,arch,n,round(time.time()-began,1),flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
