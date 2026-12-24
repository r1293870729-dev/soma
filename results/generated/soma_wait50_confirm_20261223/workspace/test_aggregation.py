"""Regression checks on archived pilot measurements in memory; never export them into the replication."""
from pathlib import Path
from statistics import fmean
import json,sys,importlib.util
import analysis_wait as A,render
from summarize_new import CLOCKS,summarize
src=Path(__file__).resolve().parent.parent/'soma_multishift_20261222'
sys.path.insert(0,str(src))
spec=importlib.util.spec_from_file_location('arch',src/'summarize_new.py')
arch=importlib.util.module_from_spec(spec);spec.loader.exec_module(arch)
plan=json.loads((src/'plan.json').read_text())
arch.ROOT=src;arch.PLAN=plan
def get_edge(s):
    return json.loads((src/'runs'/f'product_fourier_{s}'/'ready.json').read_text())['edges']
A.PLAN=dict(plan,timing_seed={str(s):s for s in plan['seeds']})
render.PLAN=A.PLAN
A.edges=render.edges=get_edge
A.table=lambda *args:None
def filt(rs):
    return [r for r in rs if r['clock'] in CLOCKS and r.get('policy','late_rep')=='late_rep']
all_e=[];all_arms=[];all_series=[]
for s in plan['seeds']:
    for f in plan['sources']:
        a,b,q,r,l=arch.evaluate(f,s,'pilot')
        all_e+=filt(a);all_arms+=filt(r);all_series+=filt(l)
new={'pairs':filt(summarize(all_e,[],[],all_arms)[1]),'series':all_series,'window_rows':all_e,'assignments':all_arms}
d=A.analysis(new)
effect=d['mean']['delta']
assert abs(effect-0.17486280962001487)<1e-5,effect
assert d['n']==3 and len(d['cells'])==8
assert {r['clock']:r['N']for r in d['counts'] if r['clock'].startswith('ema')}=={'ema50':47,'ema100':45}
sample=render.render(dict(complete=False,state='回归检查',time='dev',failed=[],ready=15,trained=15,scored=15,groups=[],active=[],links=[],stamp=0),d)
assert '50 步' in sample and '100 步' in sample
assert A.interval([0.0]*12)['p']==1
assert A.interval([1,-1]*6)['p']==1
assert A.interval([1]*12)['p']==2/4096
print('PASS pilot matched, mean 50-100 =',effect,'counts and timing decomposition ok')
