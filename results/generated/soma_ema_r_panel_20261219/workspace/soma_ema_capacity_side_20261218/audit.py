"""Audit checks: no import path writes, no main training, no log rewriting."""
import sys,json,hashlib,collections,math,csv,statistics,itertools,subprocess
from pathlib import Path
here=Path(__file__).resolve().parent
orig=here.parent/'soma_ema_p3_20261218'
base=here.parent/'soma_ema_common_20261216'
sys.path.insert(0,str(orig))
from screen import item,seal_choice,NETS,families
import engine as e
from confirm import getlock
from audit_selected import check_headers,sched,sha
from check_results import read
def load(p):
    return json.loads(p.read_text())
def sel(q):
    return {a:(q[a]['model'],q[a]['BA'],[(y['at'],y['keep']) for y in q[a]['events']]) for a in NETS}
def run():
    check_headers()
    result=subprocess.run([sys.executable,'-B',str(orig/'check_results.py')],check=True,capture_output=True,text=True)
    lock=load(orig/'protocol/replication_lock.json')
    win=load(orig/'protocol/winner.json')
    assert getlock()==lock and seal_choice()==win
    passed=[k for k in win['grid'] if k['state']=='qualified']
    comps=[]
    for ds in e.PLAN['datasets']:
        for family,seed in itertools.product(families(ds),e.PLAN['dev']):
            q=[sel(item(ds,family,seed,x['rule'],x['tier'])) for x in passed]
            comps.extend([all(w[a]==q[0][a] for w in q) for a in NETS])
    counts=collections.Counter()
    groups=collections.defaultdict(dict)
    bycohort=collections.Counter()
    effect=collections.Counter()
    commit=collections.Counter()
    for row in read('trajectories'):
        family,s,arm,sample=row['source'],int(row['seed']),row['method'],row['sample']
        p=orig.parent/row['path']; b=p.with_name('probe_'+p.name)
        assert sha(p)==row['trajectory_sha256'] and sha(b)==row['probe_sha256']
        raw,q=load(p),load(b)
        assert sha(p.with_suffix('.pt'))==raw['sha']
        assert q['raw_sha']==sha(p) and raw['model']==row['model']==q['model'] and e.digestcheck(raw,q)
        assert raw['seed']==s and family==raw['family'] and raw['steps']==3000+20*len(raw['edits'])
        assert all(math.isclose(q['tasks'][a],float(row[a]),abs_tol=1e-10) for a in q['tasks'])
        assert all(math.isfinite(z['BA']) and abs(z['BA']-q['tasks'][k])<1e-9 and sum(z['support'])==512 and min(z['support'])>0 for k,z in q['raw_tasks'].items())
        assert float(row['BA'])==q['BA']
        times=[v['t'] for v in raw['edits']]
        if arm=='ema_R':
            assert times==[u[0] for u in e.decisions(raw['rows'],'up',100)]
        else:assert times==sched(len(times),arm,s,family)
        groups[(sample,family,s)][arm]=[raw['init'],raw['order'],q['probe_hash'],len(times)]
        counts['terminal']+=1;counts['probes']+=len(q['tasks'])
        for g in raw['edits']:
            assert g['grow']==(e.ratio(g)>float(row['lambda_P3'])) and g['max_jump']<1e-5
            assert all(y['last']<=g['t'] for y in g['banks'].values())
            counts['events']+=1
            counts['old_cut_field_differs']+=int(abs(g['cut']-g['unit_cost']*float(row['lambda_P3']))>1.e-10)
            counts['growth']+=int(g['grow'])
            counts['hold_20_steps']+=int(not g['grow'])
            counts['blocked_by_charge']+=int(not g['grow'] and g['net_before_penalty']>0)
        bycohort[(sample,row['source_type'])]+=1
    for z in groups.values():
        assert set(z)==set(NETS) and all(z[a]==z['ema_R'] for a in NETS)
    for u in read('branch_changes'):
        effect[u['sample']+'_'+u['dataset']]+=int(u['diverged'])
    for q in read('paired'):
        commit[q['sample']]+=int(min(float(q['vs_periodic']),float(q['vs_random']))>0)
    rep=dict(raw_checks=counts,paired_source_groups=len(groups),checked=result.stdout.splitlines()[-1],
             same_signature_reproduction=True,base_pack_prior_rules=load(base/'results/choice.json')['n_screened'],
             candidates=len(win['grid']),qualified=[(q['rule'],q['lam']) for q in passed],tiers_exact_same_models=[sum(comps),len(comps)],
             evaluated_domains=collections.Counter(len(z['scores']) for z in win['grid']),dev_selection=lock['rule'],
             changes_vs_zero_cost=effect,strict_wins=commit,
             origins={str(k):v for k,v in bycohort.items()},
             plan_sha=sha(orig/'protocol/plan.json'),replication_lock_sha=sha(orig/'protocol/replication_lock.json'),
             hash_off_event=sha(base/'configs/off_event.csv'),off_event_in_frozen_files='configs/off_event.csv' in load(base/'configs/frozen.json')['files'])
    (here/'audit.json').write_text(json.dumps(rep,indent=2,ensure_ascii=False))
    print(json.dumps(rep,ensure_ascii=False))
if __name__=='__main__':run()
