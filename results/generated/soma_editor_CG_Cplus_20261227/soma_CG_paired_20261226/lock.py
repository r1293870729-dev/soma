import ast
from worker import *
require_core()
for k in ['six.py','streams_new.py','clocks.py','shared.py','admission.py','prefix.py']:
    assert sha(ROOT/k)==sha(ROOT.parent/'soma_graph_gate_20261225'/k)
from cg_rule import screen
def check(name):
    fn=next(x for x in ast.parse((ROOT/name).read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='screen')
    if ast.get_docstring(fn):fn.body.pop(0)
    return ast.dump(fn)
assert check('cg_rule.py')==check('original/shadow.py')
assert len(list((ROOT/'calibration').glob('*/attention/calibration.json')))==5
assert matches([],0,'cifar',825701)==dict(periodic=[],random=[])
assert len(matches([1450,1590,1620,1830],2,'cifar',825701)['periodic'])==2
p=ROOT/'policy_lock.json'
if not p.exists():write(p,lock_state())
assert read(p)==lock_state()
print(c.digest(lock_state()),'verified predeclared screen and C')
