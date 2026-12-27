from shared import *
from clocks import edges
from collections import Counter
old=ROOT.parent/'soma_graph_gate_20261225'
reg=read(ROOT/'original'/'proposal.json')
assert reg['seeds']==P['seeds']and len(set(P['seeds']))==12 and set(P['seeds']).isdisjoint(read(old/'plan.json')['seeds'])
assert all(P[k]==reg[k]for k in ['sources','horizons','ramp','steps','ops'])
assert all(P['timing_seed'][str(s)]==reg['timing_seed'][str(s)]for s in P['seeds'])
assert len(set(tuple(edges(s))for s in P['seeds']))==12
files=['six.py','clocks.py','shared.py','streams_new.py','prefix.py']+[str(x.relative_to(ROOT))for x in (ROOT/'engine').rglob('*')if x.is_file()and x.suffix in ('.json','.npy','.py')]
assert all(sha(ROOT/k)==sha(old/k)for k in files)
assert len(files)>40 and c.C['model']['beta_kl']==1
obj=dict(core=core_hash(),seeds=P['seeds'],proposal_hash=sha(ROOT/'original/proposal.json'),unchanged=pin([ROOT/k for k in files]),timing={str(s):edges(s)for s in P['seeds']})
path=ROOT/'training_lock.json'
if path.exists():assert read(path)==obj
else:write(path,obj)
require_core()
print('Frozen',len(files),'same core components','MPS',torch.backends.mps.is_available(),obj['timing'])
