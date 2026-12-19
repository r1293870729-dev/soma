"""Rebuild the published report in isolation from the portable evidence. No ML or network."""
from pathlib import Path
from statistics import fmean
from collections import defaultdict
import argparse, csv, hashlib, json, shutil, subprocess, sys, tempfile

REPO = Path(__file__).resolve().parents[2]
W = REPO / 'results/generated/soma_ema_r_panel_20261219/workspace'
E = REPO / 'reports/local/ema_r_panel_20261219'
SITE = REPO / 'docs/ema-r/index.html'
B, P, A, R, C = ('soma_ema_common_20261216', 'soma_ema_p3_20261218',
                  'soma_ema_p3_probe_audit_20261218', 'soma_ema_recovery_20261218',
                  'soma_ema_capacity_side_20261218')
ARMS = ['ema_R', 'periodic', 'random']

def read(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def near(a,b):
    assert abs(float(a)-float(b)) < 1e-8, (a,b)

def compare_runs(tmp,summary):
    bat = read(tmp/B/'reports/trajectories.csv')
    p3 = read(tmp/P/'reports/trajectories.csv')
    assert len(bat)==450 and len(p3)==297
    runs=defaultdict(list)
    for row in bat+p3:
        tasks=[float(v) for k,v in row.items() if k.startswith(('S1_','S2_','S3_')) and v]
        near(fmean(tasks),row['BA'])
        mode=row.get('mode','p3')
        split=row.get('sample',row.get('split'))
        if split=='check':
            split='used'
        key=(mode,split,row['dataset'],row.get('arm',row.get('method')))
        runs[key].append(row)
    for row in read(tmp/C/'panel/terminal_comparison.csv'):
        mode,split={'fixedDev':('fixed','dev'),'fixedCheck':('fixed','used'),
                    'dev':('p3','dev'),'used':('p3','used'),'fresh':('p3','fresh')}[row['group']]
        means=[]
        for arm in ARMS:
            byseed=defaultdict(list)
            for trial in runs[mode,split,row['dataset'],arm]:
                byseed[int(trial['seed'])].append(float(trial['BA']))
            assert len(byseed)==int(row['seeds'])
            assert all(len(v)==(2 if row['dataset']=='controlled' else 1) for v in byseed.values())
            means.append([fmean(byseed[s]) for s in sorted(byseed)])
            near(fmean(means[-1]),row[arm])
        assert sum(a>max(b,c)+1e-9 for a,b,c in zip(*means))==int(row['strict_first'])
    for ds in summary['ds']:
        for mode,info in ds['dev'].items():
            sub=runs[mode,'dev',ds['ds'],'ema_R']
            near(info['ba'],fmean(float(t['BA']) for t in sub))
            assert info['k']==sum(int(t['accepted']) for t in sub)
            assert info['n']==sum(int(t.get('N',t.get('requests'))) for t in sub)
            near(info['w'],fmean(float(t.get('dim',t.get('total_width'))) for t in sub))
    before=read(tmp/B/'reports/events.csv')
    after=read(tmp/P/'reports/decisions.csv')
    assert len(summary['examples'])==15
    for ex in summary['examples']:
        for idx,mode in enumerate(['fixed','natural','p3']):
            raw=[e for e in (after if mode=='p3' else before)
                 if e.get('sample',e.get('split'))=='dev' and e.get('mode','p3')==mode
                 and e.get('source',e.get('family'))==ex['source'] and e['seed']==ex['seed']
                 and e.get('method',e.get('arm'))=='ema_R']
            assert len(raw)==len(ex['rows'][idx])
            for e,v in zip(raw,ex['rows'][idx]):
                for k,j in zip(['J_before','J_null','J_grow'] if mode=='p3' else ['Jpre','Jnull','Jgrow'],v['js']):
                    near(e[k],j)
                near(v['g'],min(v['js'][:2])-v['js'][2])
                near(v['fee'],e.get('charge',0))
                assert int(e['t'])==v['t'] and int(e['accepted'])==v['take']
    assert summary['csv']==(tmp/C/'panel/EMA_R_protocols.csv').read_text(encoding='utf-8-sig')
    print('OK fixed / natural / P3 endpoints and all 15 development examples')

def verify(manifest=True):
    if not __debug__:
        raise RuntimeError('Do not use python -O for verification')
    if manifest:
        records=json.loads((E/'sha256.json').read_text(encoding='utf8'))
        for name,expected in records.items():
            assert digest(REPO/name)==expected,name
        print('OK content hashes',len(records))
    with tempfile.TemporaryDirectory() as t:
        root=Path(t)/'workspace'
        shutil.copytree(W,root)
        for script in [root/P/'check_results.py',root/A/'verify.py',root/R/'verify.py']:
            subprocess.run([sys.executable,'-B',str(script)],cwd=script.parent,check=True)
        panel=root/C/'panel'
        sys.path.insert(0,str(panel))
        import comparison,compose,highlights
        # The original raw trajectory audit is local-only. Check the portable
        # audit export against the two independent decision and score ledgers.
        saved=json.loads((E/'panel_data.json').read_text(encoding='utf8'))
        compare_runs(root,saved)
        compose.quick()
        compose.terminal()
        compose.coverage()
        compose.recovery()
        compose.edits()
        comparison.pack_rates({})
        assert read(panel/'task_recovery_rates.csv')==read(W/C/'panel/task_recovery_rates.csv')
        highlights.render(saved)
        generated=(panel/'index.html').read_bytes()
        assert generated==SITE.read_bytes()==(W/C/'panel/index.html').read_bytes()
        assert read(panel/'EMA_R_highlights.csv')==read(W/C/'panel/EMA_R_highlights.csv')
        print('OK 25 selections, 135 rate rows, identical interactive HTML',digest(SITE))
        return generated

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,help='write a new, standalone HTML file')
    args=parser.parse_args()
    page=verify()
    if args.out is not None:
        with args.out.open('xb') as f:
            f.write(page)
        print('Saved',args.out)
