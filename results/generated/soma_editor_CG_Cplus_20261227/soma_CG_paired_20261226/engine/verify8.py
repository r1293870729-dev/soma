"""Rehash all registered stage-I snapshots on the training host. Never writes to runs/."""
from summarize4 import *
def verify():
    checklock(read("plans/frozen.json")["files"])
    rows=[];total=0
    for f in P['families']:
        for s in [P['cover'],*P['eval']]:
            folder=ROOT/'runs'/f'{f}_{s}';v=read(folder/'ready.json')
            checklock(v['lock']); assert v['f']==f and v['s']==s
            assert set(map(int,v['snapshots']))==(set(read(folder/'trial'/'complete.json')['times']) if s in P['eval']else set(range(600,1301,100)))
            for t,index in sorted(v['snapshots'].items(),key=lambda z:int(z[0])):
                path=folder/'scratch'/f'{t}.pt'
                h=hashlib.sha256()
                with path.open('rb')as fd:
                    for chunk in iter(lambda:fd.read(1024*1024),b''):h.update(chunk)
                assert h.hexdigest()==index['file_hash'],path
                total+=path.stat().st_size
                rows.append(dict(source=f,seed=s,role=v['kind'],t=t,bytes=path.stat().st_size,sha256=h.hexdigest(),matched=True))
        print('Verified',f,'cumulative',len(rows),flush=True)
    assert len(rows)==40+len(list((ROOT/'runs').glob('*/trial/*/record.json')))
    report('parent_hashes',rows)
    print('Verified',len(rows),'full snapshot hashes',total,'bytes')
if __name__=='__main__':verify()
