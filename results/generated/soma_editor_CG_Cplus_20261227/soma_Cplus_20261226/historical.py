"""One-step paired decisions on fixed historical EMA opportunities only. No stitched scores."""
import json, hashlib, csv, statistics as stat, math, time, os
from pathlib import Path
from acceptance import assess,choose
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'soma_CG_paired_20261226'
out=ROOT/'reports'
def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def archive():
    cfg=read(ROOT/'plan.json')
    base=read(ROOT/'engine/vendor/core/reference/configs/run.json')
    data=[];files={}
    for p in sorted((OLD/'runs').glob('*/*/*/result.json')):
        r=read(p)
        if r['seed']>cfg['historical_cutoffs'][r['dataset']]:continue
        assert digest(p)==read(p.parent/'audited.json')['sha']
        assert p.relative_to(OLD).parts[1]==r['source']+'_'+str(r['seed'])
        t=p.parent/(r['policies']['C_ema']['run']+'.json')
        assert read(p.parent/'locked_paths.json')['C_ema']['sha']==digest(t)
        files[str(p.relative_to(OLD))]=digest(p);files[str(t.relative_to(OLD))]=digest(t)
        v=read(t);ev=v['events']
        for a in ('ema','periodic','random'):
            x=read(p.parent/(r['policies']['C_'+a]['run']+'.json'))
            for e in x['events']:
                assert choose({k:b['nomination'] for k,b in e['candidates'].items()})==e['nominees']['C']
        identity={k:r[k] for k in ('dataset','source','seed','case')}
        entry=dict(**identity,request=None,pick='none',C='null',Cplus='null',status='no_request',C_pp=0.,Cplus_pp=0.,change_pp=0.,
                lower_a=None,lower_b=None,margin_C=None,cap=None,margin_plus=None,energy_cost=None,delta_mse=None,task_change={},choice_hash='')
        if ev:
            e=ev[0];pick=e['nominees']['C'];l=e['losses'];y=e['candidates'][pick]
            dim=math.prod(base['datasets'][r['dataset']]['shape'])
            z=assess(y['nomination'],y['confirm'],y['cost'],l['null'],l[pick],dim,base['model']['sigma'])
            before=pick if z['C'] else 'null';after=pick if z['Cplus'] else 'null'
            assert before==e['decision']['C']==r['forks']['decisions']['C'] and e['request']==r['forks']['request']
            # Candidate scores come from the observed exact first fork, not future online logs.
            b=r['forks']['by_arm'];a=b[before];q=b[after]
            assert set(a['task_gain'])==set(q['task_gain'])
            x={k:q['task_gain'][k]-a['task_gain'][k]for k in q['task_gain']}
            assert math.isclose(stat.fmean(x.values()),q['gain']-a['gain'],abs_tol=1.e-8)
            entry.update(request=e['request'],pick=pick,C=before,Cplus=after,status=z['reason'],C_pp=a['gain'],Cplus_pp=q['gain'],
                         change_pp=q['gain']-a['gain'],lower_a=z['rank'],lower_b=z['check'],margin_C=z['margin_C'],cap=z['budget'],
                         margin_plus=z['margin_plus'],energy_cost=z['mse_cost'],delta_mse=z['edit_mse']-z['base_mse'],
                         task_change=x,choice_hash=e['parent'])
        data.append(entry)
    assert len(data)==78 and len({(r['source'],r['seed'],r['case'])for r in data})==78
    summary={}
    for ds in cfg['historical_cutoffs']:
        a=[r for r in data if r['dataset']==ds]
        changed=[r for r in a if r['C']!=r['Cplus']]
        n=len(a)
        assert n==(48 if ds=='controlled'else 10)
        summary[ds]=dict(n=n,fired=sum(bool(r['request'])for r in a),changed=len(changed),
                      C=sum(r['C']!='null'for r in a),Cplus=sum(r['Cplus']!='null'for r in a),
                      mean_C=stat.fmean(r['C_pp']for r in a),mean_Cplus=stat.fmean(r['Cplus_pp']for r in a),
                      mean_delta=stat.fmean(r['change_pp']for r in a),
                      w=sum(r['change_pp']>1e-9 for r in changed),l=sum(r['change_pp']<-1e-9 for r in changed),
                      mse_worse=sum(r['delta_mse']>0 for r in changed))
    with (out/'historical_first.csv').open('w',encoding='utf-8-sig',newline='')as h:
        writer=csv.DictWriter(h,fieldnames=list(data[0]));writer.writeheader()
        for row in data:writer.writerow(dict(row,task_change=json.dumps(row['task_change'])))
    (out/'historical.json').write_text(json.dumps(dict(summary=summary,hashes=files,rule_sha=digest(ROOT/'acceptance.py')),indent=1))
    print(json.dumps(summary,indent=1))
if __name__=='__main__':archive()
