"""Redundant CSV checks, no training. Recompute enablement by enumerating each step."""
from summary import *
from collections import defaultdict
def table(fn):
    with (here/(fn+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def close(a,b):assert abs(float(a)-float(b))<1e-8,(a,b)
def replay():
    check_base()
    assert get(here/'temporary_lock.json')['code']==sha(here/'temporary.py')
    temp=get(here/'temporary_signs.json')
    tr=table('temporary_summary')
    assert len(tr)==40 and len(table('temporary_anchors'))==1152
    refs=[]
    for s,f in product(seeds,gens):
        p=here/'estimated'/f'{f}_{s}';meta=get(here/'streams'/p.name/'manifest.json')
        d=get(p/'temporary.json')
        assert d['stamp']==sha(here/'temporary_lock.json') and d['times']==meta['schedule'] and d['base']==sha(p/'scores.json')
        assert len(d['measurements'])==4
        for item in d['measurements']:
            assert item['seed']==s and item['src']==f
            assert item['t']==meta['edges'][item['stage']-2]-1+item['lag']
            close(fmean(item['tasks'].values()),item['on'])
            close(fmean(item['base'].values()),item['off'])
            refs.append((d['times'],item))
    for r in tr:
        d=r['delay'];span=int(r['span'])
        assert int(r['extra_dim_steps'])==2*span*8
        wins=defaultdict(dict)
        for arm in arms:
            scores=defaultdict(list);active=0
            for ag,v in refs:
                ticks=ag[d][arm];assert len(ticks)==2 and ticks[1]-ticks[0]>=320
                hit=any(t<=v['t']<t+span for t in ticks)
                active+=hit
                scores[v['seed']].append(v['on'] if hit else v['off'])
            assert active==int(r[arm+'_coverage'])
            for s,x in scores.items():
                assert len(x)==8
                wins[s][arm]=fmean(x)
            close(fmean(z[arm]for z in wins.values()),r[arm])
        assert sum(v['ema_R']>max(v['periodic'],v['random'])+1e-9 for v in wins.values())==temp[d+'_'+str(span)]['both']
    q=table('coverage_rows');assert len(q)==204*2*2*3*3
    ctable=table('coverage')
    assert len(ctable)==60
    old=here.parent/'soma_ema_p3_20261218'
    oldtimes=get(here.parent/'soma_ema_common_20261216'/'configs/plan.json')['layouts']
    groups=defaultdict(dict)
    for r in q:
        key=tuple(r[k]for k in ('group','source','seed','substrate','delay','horizon','span'))
        groups[key][r['arm']]=r
    for g in groups.values():
        assert len(g)==3 and len({z['N']for z in g.values()})==1
    # Independent brute-force counting on all 24 fresh streams.
    for r in q:
        if r['group']!='new':continue
        meta=get(here/'streams'/(r['source']+'_'+r['seed'])/'manifest.json')
        ticks=meta['schedule'][r['delay']][r['arm']]
        active={i for t in ticks for i in range(t,t+int(r['span']))}
        n=sum(i in active for t in meta['edges'] for i in range(t,t+int(r['horizon'])))
        close(100*n/(2*int(r['horizon'])),r['coverage'])
    for z in ctable:
        sub=[r for r in q if all(z[k]==r[k]for k in ('group','dataset','delay','horizon','span'))]
        tmp=defaultdict(list)
        for r in sub:tmp[int(r['seed']),r['arm']].append(float(r['coverage']))
        assert len(tmp)==36
        for arm in arms:
            close(fmean(fmean(v) for (s,a),v in tmp.items() if a==arm),z[arm])
    assert sum(int(z['strict_wins']) for z in ctable if z['delay']=='0' and z['group']=='old' and z['span']==z['horizon']=='200')==47
    assert len(table('actions'))==288 and len(table('native_summary'))==144
    assert len(table('by_stream'))==144 and len(table('tasks'))==864
    print('Verification passed: 24 matched parent trajectories, 96 probe timestamps, 40 temporary rules, 204 traces for timing, 144 native requests.')
if __name__=='__main__':replay()
