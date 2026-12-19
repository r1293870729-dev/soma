"""Executable analysis of positive-cost conditional editing. Only dev seeds determine selection."""
import engine as e
from engine import PLAN,BASE,WORK,NETS,Experiment,load,sha,signature,OUT,note,write
from trial import run
import sys,os,math,statistics,gc,hashlib,time
from statistics import fmean
from pathlib import Path
DOM=PLAN['datasets']
RULES=['up100','both100','up20','both20','up0','both0']
TIERS={k['id']:k['lambda'] for k in PLAN['tiers']}
GRID=[(rule,tier)for rule in RULES for tier in TIERS]
MAIN=('up100','one_stage')
def families(ds):return PLAN['controlled']if ds=='controlled' else [ds]
def get(case,lam):
 hits=[z for z in case['intervals']if z['lower']<=lam and (z['upper'] is None or lam<z['upper'])]
 assert len(hits)==1
 return hits[0]['arms']
def item(ds,f,s,r,t):
 b=OUT/f'{f}_{s}'
 fn=b/((r if ds=='controlled'else r+'_'+t)+'.json')
 if not fn.exists():return
 q=load(fn);assert q['stamp']==signature() and q['family']==f and q['seed']==s and q['mode']+str(q['delay'])==r
 if ds=='controlled':return get(q,TIERS[t])
 assert q['coefficient']==TIERS[t]
 return q['arms']
def summarize(bb,lam,ds,seeds):
 assert lam>0
 v={};tot=0
 for (_,seed),z in bb.items():
  assert all(len({r[k]for r in z.values()})==1 for k in ['init','order','probe_id'])
  assert len({len(r['events'])for r in z.values()})==1
  for a in NETS:
   assert abs(fmean(z[a]['tasks'].values())-z[a]['BA'])<1e-10
   for g in z[a]['events']:
    assert g['u']>0 and g['keep']==(g['g']/g['u']>lam)
 for a in NETS:
  pp=[v[a]for v in bb.values()];ev=[q for j in pp for q in j['events']]
  yy=[fmean(bb[f,s][a]['BA']for f in families(ds)) for s in seeds]
  n=len(ev);k=sum(x['keep'] for x in ev)
  v[a]=dict(ba=fmean(yy),ys=yy,mse=fmean(j['MSE']for j in pp),n=n,k=k,dim=8+k/len(pp),updates=n*40,
   charge=fmean(g['u']*lam for g in ev)if ev else 0,blocked=sum(g['g']>0 and not g['keep']for g in ev))
  tot+=40*n
 diffs={a:[x-y for x,y in zip(v['ema_R']['ys'],v[a]['ys'])]for a in NETS[1:]}
 margin=min(fmean(y)for y in diffs.values())
 return dict(dataset=ds,seeds=list(seeds),scores=v,delta=margin,pass_dev=(margin>0 and all(v[a]['k']>0 for a in NETS)),cost=tot,
     wins={k:[sum(d>0 for d in vals),sum(d==0 for d in vals),sum(d<0 for d in vals)]for k,vals in diffs.items()})
def compute(ds,r,t):
 m={(f,s):item(ds,f,s,r,t)for f in families(ds)for s in PLAN['dev']}
 if any(z is None for z in m.values()):return None
 return summarize(m,TIERS[t],ds,PLAN['dev'])
def ranking():
 vec=[]
 for r,t in GRID:
  allscores=[];status='pending'
  for ds in DOM:
   v=compute(ds,r,t)
   if v is None:break
   allscores.append(v)
   if not v['pass_dev']:
    status='fails';break
  if status!='fails'and len(allscores)==len(DOM):status='qualified'
  vec.append(dict(rule=r,tier=t,lam=TIERS[t],state=status,scores=allscores,
    floor=min((v['delta']for v in allscores),default=None),cost=sum(v['cost']for v in allscores)))
 return vec
def sortkey(rec):
 return (-rec['floor'],rec['cost'],GRID.index((rec['rule'],rec['tier'])))
def fill(ds,r,t):
 for f in families(ds):
  for s in PLAN['dev']:
   if item(ds,f,s,r,t) is not None:continue
   x=Experiment(f,s)
   if ds!='controlled':add_fixed(x)
   run(x,r,t)
   del x;gc.collect()
   if hasattr(e,'torch')and e.design.DEVICE=='mps':e.torch.mps.empty_cache()
def add_fixed(x):
 # A mandatory growth path may be reused only if every logged time and acceptance also passes the new rule.
 f=x.f;s=x.s
 folder=BASE/'results/dev/b0'/f/f'{f}_{s}';meta=load(folder/'done.json')
 assert meta['lock']==sha(BASE/'configs/frozen.json')and meta['probe_hash']==x.ref[2]
 for name in RULES:
  if name not in meta['arms']:continue
  v=meta['arms'][name];path=folder/(v['tag']+'.json')
  if path in x.seen:continue
  raw=load(path);q=path.with_name('probe_'+path.name);probe=load(q)
  assert sha(path)==v['raw'] and sha(q)==v['probe']and sha(path.with_suffix('.pt'))==raw['sha']
  assert e.digestcheck(raw,probe)and raw['lock']==meta['lock'] and probe['raw_sha']==v['raw']
  assert raw['steps']==3040 and len(raw['rows'])==3000 and raw['width']==4 and raw['seed']==s and raw['family']==f
  assert (raw['init'],raw['order'],probe['probe_hash'])==x.ref
  x.candidates.append((path,raw,probe));x.seen.add(path)
def seal_choice():
 grid=ranking();assert all(r['state']!='pending'for r in grid)
 passes=sorted((r for r in grid if r['state']=='qualified'),key=sortkey)
 return dict(stamp=signature(),grid=grid,selected=passes[0]if passes else None)
def screen():
 e.check_headers()
 for rule,tier in [MAIN]+[z for z in GRID if z!=MAIN]:
  for ds in DOM:
   if compute(ds,rule,tier)is None:
    assert ds!='controlled'
    note('dev',ds,rule,tier)
    fill(ds,rule,tier)
   v=compute(ds,rule,tier)
   note('summary',ds,rule,tier,round(v['delta'],4),v['pass_dev'])
   if not v['pass_dev']and (rule,tier)!=MAIN:break
 verdict=seal_choice()
 p=WORK/'protocol/winner.json'
 if p.exists():assert load(p)==verdict
 else:write(p,verdict)
 note('winner',verdict['selected']and [verdict['selected']['rule'],verdict['selected']['tier']])
if __name__=='__main__':
 if 'run'in sys.argv:screen()
 else:
  for r in ranking():
   print(r['rule'],r['tier'],r['state'],[round(x['delta'],4)for x in r['scores']])

