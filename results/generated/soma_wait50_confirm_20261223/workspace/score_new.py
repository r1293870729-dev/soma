"""Outcomes alone. Each group's times and treatments are committed before accessing probes."""
from paired_new import check_lock
from streams_new import *
from readout4 import Probe
def run(f,s):
    d=Stream(f,s);home=d.folder;stamp=check_lock();lock=locked()
    print('begin',d.name,d.dev,flush=True)
    assert d.dev==('cpu' if d.ds=='controlled'else 'mps')
    root=c.read(home/'ready.json');index=c.read(home/'trained.json')
    assert root['lock']==lock and index['lock']==stamp
    pr=Probe(d);count=0;start=time.time();hashes={}
    def score(filename,h,u):
        assert c.sha(filename)==h
        out=pr.score(c.fileload(filename),u)
        assert all(0<=v<=100 for v in out['tasks'].values())
        return out['tasks']
    for case in P['main']:
        d.case=case;path=home/case
        parent=c.read(path/'parent.json');assert root['units'][case]==c.sha(path/'parent.json')
        points={};data={}
        for t,h in parent['points'].items():points[t]=score(path/'points'/f'{t}.pt',h,int(t))
        c.save(path/'baseline.json',dict(parent=points,pools=pr.poolhash))
        for t,sha in index['index'][case].items():
            set_status(home/'probe_progress.json',case=case,t=int(t),count=count,total=index['count'],seconds=time.time()-start)
            folder=path/'trial'/t
            assert c.sha(folder/'record.json')==sha
            meta=c.read(folder/'record.json')
            dest=folder/'scored.json'
            if dest.exists():
                r=c.read(dest);assert r['record']==sha and r['lock']==stamp
            else:
                seen=len(pr.info)
                results={u:{k:score(folder/f'{k}_{u}.pt',h,int(u)) for k,h in by.items()} for u,by in meta['outputs'].items()}
                assert all(min(q['support'])>0 for q in pr.info[seen:])
                r=dict(lock=stamp,record=sha,observed=results,probes=pr.info[seen:])
                c.save(dest,r)
            data[t]=r['observed'];count+=1
            print('score',d.name,case,count,'/',index['count'],round(time.time()-start,2),flush=True)
        c.save(path/'score.json',dict(lock=stamp,training=c.sha(path/'trained.json'),parent=points,arms=data,pools=pr.poolhash))
        hashes[case]=c.sha(path/'score.json')
    assert count==index['count']
    set_status(home/'probe_progress.json',case='done',t=3000,count=count,total=index['count'],seconds=time.time()-start)
    c.save(home/'complete.json',dict(lock=stamp,scores=hashes,treatment=c.sha(home/'trained.json'),seconds=time.time()-start))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
