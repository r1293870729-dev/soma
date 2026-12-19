"""Validate identities, branch decisions, update counts, seeds and terminal probe files from the original immutable study."""
import sys,json,csv,math
from pathlib import Path
HOME=Path(__file__).resolve().parent
P=HOME.parent/'soma_ema_p3_20261218'
sys.path.insert(0,str(P))
import evidence as src
from confirm import LOCK,getlock,results
src.e.check_headers()
assert src.load(LOCK)==getlock()
assert src.load(P/'replicate/controlled.json')==results('controlled',getlock())
orig=list(csv.DictReader((P/'reports/trajectories.csv').open(encoding='utf-8-sig')))
tab={r['model']:r for r in orig}
assert len(tab)==len(orig)==297
events=list(csv.DictReader((P/'reports/decisions.csv').open(encoding='utf-8-sig')))
times={(r['sample'],r['source'],int(r['seed']),r['method'],int(r['t'])):r for r in events}
assert len(events)==len(times)==552
summary=[]
for sample in ('dev','used','fresh'):
 for ds in src.DOM if sample!='fresh' else ['controlled']:
    z,tr,ev,sd=src.collect(sample,*src.MAIN,ds,True)
    for row in tr:
        before=tab.pop(row['model'])
        for k,v in row.items():
            if type(v)==float:assert abs(float(before[k])-v)<1e-9
            else:assert str(v)==before[k]
    for row in ev:
        k=row['sample'],row['source'],row['seed'],row['method'],row['t']
        before=times.pop(k)
        for field,v in row.items():
            if type(v)==float:assert abs(float(before[field])-v)<1e-9
            else:assert ('' if v==None else str(v))==before[field]
    summary.append(dict(sample=sample,dataset=ds,records=len(tr),decisions=len(ev)))
    print(summary[-1],flush=True)
assert not tab and not times
hashes={str(p.relative_to(P)):src.sha(p)for p in [*(P/'protocol').glob('*.json'),*(P/'reports').glob('*.csv'),P/'reports/verified.json']}
(HOME/'reports/sources.json').write_text(json.dumps(dict(hashes=hashes,audit=summary),indent=2))
