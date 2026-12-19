"""Record task-level inputs and checks in a compact format; no image or sample IDs copied."""
import sys,csv,json,hashlib
from pathlib import Path
from collections import defaultdict
HERE=Path(__file__).resolve().parent
P=HERE.parent/'soma_ema_p3_20261218'
B=HERE.parent/'soma_ema_common_20261216'
infile=HERE/'inputs'
infile.mkdir(exist_ok=True)
def rd(p):return json.loads(p.read_text())
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def save(name,ls):
    with (infile/(name+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(ls[0]));w.writeheader();w.writerows(ls)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def extract(final):
    for k,v in rd(HERE/'reports/sources.json')['hashes'].items():assert sha(P/k)==v
    x=rd(B/'configs/plan.json')['layouts']
    x.update(rd(P/'protocol/replication_lock.json')['layouts'])
    offsets=defaultdict(list)
    for v in read(P/'reports/decisions.csv'):
        offsets[v['source'],v['seed'],v['method']].append(int(v['t']))
    results=[];profiles=[];refitted=0;nr=0;fullheads=0;restrictedheads=0
    for row in read(P/'reports/trajectories.csv'):
        family,seed,m=row['source'],row['seed'],row['method'];src=P.parent/row['path']
        z=rd(src.with_name('probe_'+src.name))
        assert z['model']==row['model']
        ident={k:row[k]for k in ['sample','dataset','seed','source','method']}
        ts=offsets.pop((family,seed,m),[])
        assert len(ts)==int(row['N'])
        profiles.append(dict(**ident,steps=' '.join(map(str,ts)),change2=x[seed][0],change3=x[seed][1],**{k:row[k]for k in ['N','extra_updates','accepted','total_width','BA','MSE','model','probe_sha256']},role_hash=z['probe_hash']))
        fn=HERE/'refits'/(family+'_'+seed+'.json')
        rv=None
        if fn.exists():
            q=rd(fn);assert q['source']==family and q['seed']==int(seed) and q['code']==sha(HERE/'refit.py')
            rv=q['arms'][m]
            assert rv['model']==z['model'] and q['probe_hash']==z['probe_hash']
            refitted+=1
        if final:assert rv
        for name,value in z['tasks'].items():
            n=len(z['raw_tasks'][name]['support'])
            assert abs(value-float(row[name]))<1e-10
            counts={}
            if rv:
                u=rv['tasks'][name]
                assert n==u['classes']
                nr+=1;fullheads+=int(u['full']['head_hash_equal']);restrictedheads+=int(u['restricted']['head_hash_equal'])
                for label,a in [('full','raw_tasks'),('restricted','restricted_tasks')]:
                    assert u[label]['support']==z[a][name]['support']
                    assert abs(u[label]['BA']-z[a][name]['BA'])<1e-9
                    counts[label+'_hits']=' '.join(map(str,u[label]['hits']))
            else:counts=dict(full_hits='',restricted_hits='')
            results.append(dict(**ident,task=name,classes=n,BA=value,BA_orig8=z['old_coords_tasks'][name],
                                counts=' '.join(map(str,z['raw_tasks'][name]['support'])),**counts))
    assert not offsets and len(profiles)==297
    save('records',profiles);save('task_scores',results)
    status=dict(models=len(profiles),refitted=refitted,tasks=len(results),verified_tasks=nr,full_heads_match=fullheads,restricted_heads_match=restrictedheads,final=final)
    (infile/'status.json').write_text(json.dumps(status,indent=2))
    print(status)
if __name__=='__main__':extract('--final'in sys.argv)
