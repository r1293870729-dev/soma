"""Pin this pilot before the first evaluation. Existing locks can only be checked."""
from worker import *
from clocks import edges
base=ROOT.parent/'soma_CG_paired_20261226'
prev=read(base/'training_lock.json')
for path,h in prev['unchanged'].items():
    assert sha(ROOT/path)==sha(base/path)==h,path
assert sha(ROOT/'admission.py')==sha(base/'admission.py')
assert sha(ROOT/'reference/worker.py')==sha(base/'worker.py')
old=read(base/'plan.json')
assert all(old[k]==P[k]for k in ('steps','ops','main','sources','ramp','horizons','cons_noise','slot'))
assert len(set(P['seeds']))==3 and set(P['seeds']).isdisjoint(old['seeds'])
assert len({tuple(edges(s))for s in P['seeds']})==3
assert c.C['model']['sigma']==.1 and c.C['model']['beta_kl']==1.0
def lock(path,obj):
    if not path.exists():
        assert not list(R.glob('*/*/*/result.json'))
        write(path,obj)
    assert read(path)==obj
lock(ROOT/'training_lock.json',dict(core=core_hash(),timing={str(s):edges(s)for s in P['seeds']},source=prev['core'],unchanged=prev['unchanged']))
require_core()
lock(ROOT/'policy_lock.json',lock_state())
print('locked',c.digest(lock_state()),read(ROOT/'training_lock.json')['timing'])
