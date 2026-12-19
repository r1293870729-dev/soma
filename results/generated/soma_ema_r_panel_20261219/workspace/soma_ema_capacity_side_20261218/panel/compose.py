"""Build only this report from the local frozen SOMA exports. No ML imports."""
from pathlib import Path
from collections import defaultdict, Counter
from statistics import fmean
from itertools import product
import json, csv, hashlib
HERE=Path(__file__).resolve().parent
S=HERE.parent
A=S.parent/'soma_ema_p3_probe_audit_20261218'/'reports'
R=S.parent/'soma_ema_recovery_20261218'/'reports'
arms=['ema_R','periodic','random']
datasets=['controlled','cifar','dsprites','shapes3d']
D={}
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def obj(p): return json.loads(p.read_text())
def check(a,b):
    assert abs(a-float(b))<1e-8,(a,b)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def group(rows,keys):
    out=defaultdict(list)
    for r in rows:out[tuple(r[k] for k in keys.split())].append(r)
    return out
def trio(rows,field,arm='arm'):
    return [fmean(float(x[field]) for x in rows if x[arm]==a) for a in arms]
def summary(vv):
    return [fmean(x) for x in zip(*vv)],sum(x>max(y,z)+1e-9 for x,y,z in vv)
def near(a,b):
    for x,y in zip(a,b):check(x,y)

def quick():
    out=[]
    for path in sorted(S.glob('estimated/*/temporary.json')):
        z=obj(path); parent=obj(S/'streams'/path.parent.name/'manifest.json')
        assert z['base']==sha(path.with_name('scores.json')) and z['stamp']==sha(S/'temporary_lock.json')
        assert parent['schedule']==z['times'] and parent['steps']==3000
        for m in z['measurements']:
            check(fmean(m['tasks'].values()),m['on']); check(fmean(m['base'].values()),m['off'])
            assert parent['edges'][m['stage']-2]==m['t']-m['lag']+1
        out.append(dict(t=z['times'],m=z['measurements'],edges=parent['edges'],s=parent['seed'],src=parent['source']))
    assert len(out)==24 and sum(len(x['m']) for x in out)==96
    signs=obj(S/'temporary_signs.json')
    for row in read(S/'temporary_summary.csv'):
        d=row['delay']; l=int(row['span']); acc=defaultdict(lambda:[[],[],[]])
        for i,a in enumerate(arms):
            active=0
            for raw in out:
                starts=raw['t'][d][a]
                assert len(starts)==2 and starts[1]-starts[0]>=320
                for m in raw['m']:
                    use=any(t<=m['t']<t+l for t in starts)
                    active+=use
                    acc[raw['s']][i].append(m['on'] if use else m['off'])
            check(active,row[a+'_coverage'])
        av,w=summary([[fmean(y) for y in x] for x in acc.values()])
        near(av,[row[a] for a in arms])
        check(w,signs[d+'_'+str(l)]['both'])
    D['quick']=out

def terminal():
    hist=read(A/'task_by_seed.csv')
    cls={}; table={}
    for (co,ds,task),rows in group(hist,'sample dataset task').items():
        cls.setdefault(ds,{})[task]=int(rows[0]['classes'])
        data={int(r['seed']):[float(r[a]) for a in arms] for r in rows}
        assert len(data)==len(rows)==(3 if co=='dev' else 12)
        table.setdefault(co,{}).setdefault(ds,{})[task]=data
    assert len(hist)==402 and sum(len(x) for x in cls.values())==22
    for row in read(A/'by_seed.csv'):
        if row['measure']!='BA': continue
        raw=table[row['sample']][row['dataset']]
        vv=[r[int(row['seed'])] for r in raw.values()]
        near(summary(vv)[0],[row[a] for a in arms])
    for co,expect in [('dev',(9,13,32)),('used',(14,7,85)),('fresh',(4,2,25))]:
        first=taskw=sw=0
        for ds,bt in table[co].items():
            for v in bt.values():
                av,w=summary(v.values());taskw+=av[0]>max(av[1:])+1e-9;sw+=w
            first+=summary([summary([v[s] for v in bt.values()])[0] for s in next(iter(bt.values()))])[1]
        assert expect==(first,taskw,sw),(co,first,taskw,sw)
    D.update(classes=cls,hist=table)
    data=read(S/'tasks.csv'); end={}; meta={}
    assert len(data)==864
    for (d,s,t),rs in group(data,'delay seed task').items():
        assert len(rs)==6
        end.setdefault(d,{}).setdefault(t,{})[int(s)]=[trio(rs,k) for k in ['BA','BA_fixed','BA_base','BA_projection']]
    for (d,s),rs in group(read(S/'by_seed.csv'),'delay seed').items():
        for i,k in enumerate(['BA','BA_fixed','BA_base','BA_projection']):
            near(trio(rs,k),summary([v[int(s)][i] for v in end[d].values()])[0])
        meta.setdefault(d,{})[s]=trio(rs,'k')
    D.update(end=end,width=meta)

def coverage():
    base=group(read(S/'coverage_rows.csv'),'group dataset delay horizon span')
    rr=[]
    for u in read(S/'coverage.csv'):
        k=tuple(u[x] for x in 'group dataset delay horizon span'.split())
        vals={int(s):trio(rows,'coverage') for (s,),rows in group(base[k],'seed').items()}
        av,w=summary(vals.values()); near(av,[u[a] for a in arms]); check(w,u['strict_wins'])
        rr.append([*k,vals,float(u['mean_N']),float(u['mean_active'])])
    assert len(rr)==60
    D['cv']=rr

def integral(q):
    z=sorted((int(r['k']),float(r['BA'])) for r in q)
    return sum((b-a)*(x+y)*.5 for (a,x),(b,y) in zip(z,z[1:]))/(z[-1][0]-z[0][0])
def recovery():
    raw=read(R/'task_scores.csv')
    assert len(raw)==19728
    old=group(raw,'dataset stage task')
    out={}
    for q in read(R/'probe_windows.csv'):
        if q['measure']!='BA': continue
        ds,st,t=q['dataset'],q['stage'],q['task']
        by=group(old[ds,st,t],'seed method source')
        vals=defaultdict(lambda:[[],[],[]])
        for (s,m,_),v in by.items():vals[int(s)][arms.index(m)].append(integral(v))
        scores={s:list(map(fmean,val)) for s,val in vals.items()}
        av,w=summary(scores.values());near(av,[q[a] for a in arms]);check(w,q['strict'])
        rows=group(old[ds,st,t],'k')
        pts=[[int(j),*[round(x,7) for x in trio(rs,'BA','method')]] for (j,),rs in rows.items()]
        out.setdefault(ds,{}).setdefault(st,{})[t]=[q['role'],scores,sorted(pts)]
    D['rec']=out
    states=read(R/'states.csv')
    assert len(states)==1080
    D['drops']=[]
    for (ds,stage,k),rs in group(states,'dataset stage threshold').items():
        by=group(rs,'source seed')
        hist=Counter()
        for rr in by.values():
            assert len(rr)==3
            hist[tuple({'no_sustained_drop':0,'recovered':1,'censored':2}[next(v['state'] for v in rr if v['method']==m)] for m in arms)]+=1
        D['drops'].append([ds,int(stage),int(k),[[*t,n] for t,n in hist.items()]])
    D['gaps']={}
    for (ds,st),rows in group(read(R/'transitions.csv'),'dataset stage').items():
        D['gaps'].setdefault(ds,{})[st]={s:trio(rr,'deficit','method') for (s,),rr in group(rows,'seed').items()}
    D['gapSeries']={}
    for (ds,st),rows in group(read(R/'measured.csv'),'dataset stage').items():
        D['gapSeries'].setdefault(ds,{})[st]=sorted([[int(k),*trio(rr,'gap','method')] for (k,),rr in group(rows,'k').items()])

def edits():
    native=read(S/'native_summary.csv')
    assert len(native)==144
    D['counts']=[]
    for m in arms:
        rs=[r for r in native if r['arm']==m]
        D['counts'].append([sum(r['adopt']=='before' for r in rs),sum(r['adopt']=='same' for r in rs),sum(int(r['k'])>0 for r in rs)])
    assert D['counts']==[[10,33,5],[14,29,5],[27,13,8]]
    D['effect']={r['candidate']:[float(r[a+'_relative_pct']) for a in arms] for r in read(S/'native_effects.csv')}
    assert obj(S/'spec.json')['cost']['coefficient']==0.00016
def export():
    quick(); terminal(); coverage(); recovery(); edits()
    from comparison import extend
    extend(D)
    data=json.dumps(D,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')
    js=(HERE/'panel.js').read_text()
    for code,fn in [('OVERVIEW','overview.js'),('RATES','recovery_rates.js'),('ROUTING','routing.js')]:
        tag='// INSERT-'+code
        assert js.count(tag)==1
        js=js.replace(tag,(HERE/fn).read_text())
    layout=(HERE/'view.html').read_text().replace('%%LOGIC%%',js).replace('%%EXTRA_CSS%%',(HERE/'comparison.css').read_text())
    assert layout.count('%%PAYLOAD%%')==1
    (HERE/'full.tmp').write_text(layout.replace('%%PAYLOAD%%',data))
    (HERE/'full.tmp').replace(HERE/'full.html')
    from highlights import publish
    publish()
    print('Verified. 40 timing variants, 864 terminal scores, 402 archive comparisons, 60 coverage rows, 19728 recovery scores, 144 decisions.',len(data))
if __name__=='__main__':export()
