"""Read-only coverage checks. Pending pairs never enter the primary analysis."""
import ast
import math
import unittest
from analysis import ROOT, DIR, P, D, SETTINGS, read, sha
from report import image_matrix

def definitions():
    tree=ast.parse((ROOT/'engine/vendor/core/reference/src/data.py').read_text())
    return next(ast.literal_eval(a.value) for a in tree.body
                if isinstance(a,ast.Assign) and getattr(a.targets[0],'id',None)=='DEFS')

def verify_progress():
    lock=read(ROOT/'training_lock.json')
    policy=read(ROOT/'policy_lock.json')
    assert policy['core']==lock['core']
    for rel,h in {**lock['unchanged'],**policy['files']}.items():
        assert sha(ROOT/rel)==h,rel
    inventory=read(DIR/'role_audit.json')
    expected={(f,s) for f in P['sources'] for s in P['seeds']}
    assert len(inventory)==len(expected)==15
    assert {(v['source'],v['seed']) for v in inventory if not v['missing']
            and v['distinct_probe_ids']>0}==expected
    defs=definitions()
    complete=[]
    starts=set()
    for f,s in sorted(expected):
        home=ROOT/'runs'/f'{f}_{s}'/'attention'
        dataset=D[f]
        dev='cpu' if dataset=='controlled' else 'mps'
        times=lock['timing'][str(s)]
        assert times[0]>600
        if not (home/'prefix600.json').exists():
            continue
        stages=[]
        for n in (128,600):
            p=read(home/f'prefix{n}.json')
            assert (p['core'],p['device'],p['sha'])==(lock['core'],dev,sha(home/f'prefix{n}.pt'))
            assert len(p['rows'])==n
            for index,a in enumerate(p['rows'],1):
                assert a['t']==index and math.isfinite(a['J']) and math.isfinite(a['mse'])
                assert (a['R'] is None if index<=20 else math.isfinite(a['R']))
            stages.append(p)
        assert stages[0]['rows']==stages[1]['rows'][:128]
        assert stages[0]['initial']==stages[1]['initial']
        starts.add((f,s))
        data={}
        for case in P['main']:
            path=home/case
            if not (path/'result.json').exists():
                continue
            r=read(path/'result.json')
            assert (r['source'],r['seed'],r['case'],r['dataset'])==(f,s,case,dataset)
            assert r['device']==dev and r['edges']==times
            assert r['initial']==p['initial'] and r['prefix']==p['state']
            stream=read(path/'plain.json')['rows']
            assert len(stream)==P['steps'] and stream[:600]==p['rows']
            data[case]=stream
            for k in SETTINGS:
                for x in r['scored'][k]['samples']:
                    current=sum(x['t']>=t for t in times)
                    assert set(x['tasks'])=={name for name,j,_,_ in defs[dataset] if j<=current}
            complete.append(r)
        if len(data)==2:
            for i,(x,y) in enumerate(zip(data['abrupt'],data['gradual']),1):
                if not any(t<=i<t+P['ramp']-1 for t in times):
                    assert x['order']==y['order'],(f,s,i)
    return starts,complete

class CheckCoverage(unittest.TestCase):
    def test_current_run(self):
        starts,complete=verify_progress()
        self.assertEqual(30,len(D)*len(P['seeds'])*len(P['main']))
        cells=image_matrix(complete,{})
        self.assertEqual(len(cells),9)
        for c in cells:
            if (c['source'],c['seed']) in starts:
                self.assertTrue(c['ready'])
        self.assertEqual(sum(int(a[t]) for a in cells for t in P['main']),
                         sum(r['dataset']!='controlled' for r in complete))

if __name__=='__main__':
    unittest.main()
