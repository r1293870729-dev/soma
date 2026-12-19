"""Independent reconstruction of every reported request, score, and pairing on the selected paths."""
from screen import *
from confirm import LOCK,RUN
from archive_check import OLDSEEDS,ROOT as OLDOUT
import csv,io
R=WORK/'reports'
def csvfile(name,arr):
 if not arr:return
 f=io.StringIO(newline='')
 keys=list(dict.fromkeys(k for r in arr for k in r))
 w=csv.DictWriter(f,fieldnames=keys)
 w.writeheader();w.writerows(arr)
 dest=R/(name+'.csv')
 tmp=dest.with_suffix('.csv.tmp')
 tmp.write_text(f.getvalue(),encoding='utf-8-sig');tmp.replace(dest)
def collect(study,r,t,ds,validate):
 lam=TIERS[t]
 seeds=dict(dev=PLAN['dev'],used=OLDSEEDS,fresh=PLAN['holdout'])[study]
 bb={};rows=[];evlist=[];differences=[]
 for f in families(ds):
  for sd in seeds:
   if study=='dev':
    vv=item(ds,f,sd,r,t)
    if vv is None:return
   else:
    dest=(OLDOUT if study=='used' else RUN)/f'{f}_{sd}'/('p3.json'if study=='used' else 'sealed.json')
    if not dest.exists():return
    q=load(dest)
    assert q['stamp']==signature() and q['family']==f and q['seed']==sd
    assert q['mode']+str(q['delay'])==r and q['coefficient']==lam
    if study=='fresh':assert q['lock']==sha(LOCK)
    vv=q['arms']
   bb[f,sd]=vv
 for (f,sd),pack in bb.items():
  n=len(pack['ema_R']['events'])
  first={};prefix={}
  for a in NETS:
   z=pack[a];events=z['events'];assert len(events)==n
   ts=[v['at']for v in events]
   assert all(610<=x<=2800 and x%10==0 for x in ts)
   assert all(v-u>=320 for u,v in zip(ts,ts[1:]))
   if a!='ema_R':assert ts==e.sched(n,a,sd,f)
   path=WORK.parent/z['source'];score=path.with_name('probe_'+path.name)
   if validate:
    assert sha(path)==z['hash']and sha(score)==z['probe']
    raw=load(path);probe=load(score)
    assert sha(path.with_suffix('.pt'))==raw['sha']and z['model']==raw['model']==probe['model']
    assert probe['raw_sha']==z['hash']and probe['probe_hash']==z['probe_id'] and z['init']==raw['init'] and z['order']==raw['order']
    assert z['BA']==probe['BA']and z['MSE']==probe['mse']and z['tasks']==probe['tasks']
    assert len(raw['rows'])==3000 and raw['steps']==3000+20*n and raw['width']==4 and raw['seed']==sd
    assert [u['t']for u in raw['edits']]==ts
    assert len(probe['tasks'])==dict(controlled=6,cifar=3,dsprites=6,shapes3d=7)[ds]
    assert all(sum(v['support'])==512 and min(v['support'])>0 for v in probe['raw_tasks'].values())
    if a=='ema_R':
     mode='both' if r.startswith('both')else'up'
     found=e.decisions(raw['rows'],mode,int(r[len(mode):]))
     assert [(x['at'],x['confirm'],x['direction'],x['score'])for x in events]==found
    prefix[a]=raw['rows'][:ts[0] if ts else 3000]
   d=4
   common=dict(sample=study,rule=r,lambda_P3=lam,dataset=ds,source=f,seed=sd,method=a)
   for i,v in enumerate(events):
    h=dict(controlled=128,cifar=4096,dsprites=8192,shapes3d=4096)[ds]
    unit=(math.log((d+2)/(d+1))+(3*h+2)*math.log(2048)/2)/2048
    cost=v['u']*lam
    assert cost>0 and abs(unit-v['u'])<1e-9 and v['keep']==(v['g']>cost)
    if validate:
     y=raw['edits'][i];assert v['g']==min(y['pre']['J'],y['local_null']['J'])-y['child']['J']
     assert y['unit_cost']==v['u']and bool(y['grow'])==v['keep'] and y['new_width']==d+1
     assert y['max_jump']<1e-5 and y['eval_rows']==y['warm_rows']==512
     assert all(b['last']<=y['t']for b in y['banks'].values())
     if i in first:assert first[i]==y['warm_idx']
     else:first[i]=y['warm_idx']
    evlist.append(dict(**common,i=i+1,t=v['at'],alarm=v.get('confirm'),direction=v.get('direction'),S=v.get('score'),
       J_before=y['pre']['J'] if validate else None, J_null=y['local_null']['J'] if validate else None, J_grow=y['child']['J'] if validate else None,
       G=v['g'],P3_unit=v['u'],charge=cost,net=v['g']-cost,accepted=int(v['keep']),blocked_positive_gain=int(v['g']>0 and not v['keep']),dc_before=d))
    d+=int(v['keep'])
   if validate:
    assert d==4+raw['mask'].count('1')
    assert all(z0['dc']==4+sum(v['keep']and v['at']<z0['t']for v in events)for z0 in raw['rows'])
   rows.append(dict(**common,N=n,accepted=d-4,total_width=d+4,extra_updates=40*n,kept_updates=20*n,BA=z['BA'],MSE=z['MSE'],
      source_type=('fixed' if '/results/dev/b0/'in z['source'] else 'natural')if z['source'].startswith(PLAN['base']+'/')else 'new_branch',
      path=z['source'],model=z['model'],trajectory_sha256=z['hash'],probe_sha256=z['probe'],**z['tasks']))
  if validate:
   for a in NETS[1:]:
    assert all(abs(u['mse']-v['mse'])<1e-5 for u,v in zip(prefix[a],prefix['ema_R']))
 z=summarize(bb,lam,ds,seeds)
 for i,sd in enumerate(seeds):
  xx={a:z['scores'][a]['ys'][i] for a in NETS}
  differences.append(dict(sample=study,rule=r,lambda_P3=lam,dataset=ds,seed=sd,**xx,vs_periodic=xx['ema_R']-xx['periodic'],vs_random=xx['ema_R']-xx['random']))
 return z,rows,evlist,differences
def build(validate=False):
 e.check_headers();grid=ranking()
 w=WORK/'protocol/winner.json'
 chosen=load(w)['selected']if w.is_file()else None
 jobs=[('dev',*MAIN),('used',*MAIN)]
 if chosen:
  sel=chosen['rule'],chosen['tier']
  if sel!=MAIN:jobs.append(('dev',*sel))
  jobs.append(('fresh',*sel))
 rows=[];events=[];paired=[];allstats=[];metrics=[];bounds=[]
 for study,r,t in jobs:
  results=[]
  for ds in DOM:
   got=collect(study,r,t,ds,validate)
   if not got:continue
   z,tr,ev,sd=got
   for k,v in z['scores'].items():
    metrics.append(dict(sample=study,rule=r,lambda_P3=TIERS[t],dataset=ds,arm=k,**{j:q for j,q in v.items()if j!='ys'},margin=z['delta']if k=='ema_R'else None))
   results.append(z);rows+=tr;events+=ev;paired+=sd
  allstats.append(dict(sample=study,rule=r,tier=t,lam=TIERS[t],results=results))
 for r in RULES:
  maps={(f,s):load(OUT/f'{f}_{s}'/(r+'.json'))for f in families('controlled')for s in PLAN['dev']}
  x=sorted({v['lower'] for m in maps.values() for v in m['intervals']})
  for i,l in enumerate(x):
   h=x[i+1]if i+1<len(x)else None
   key=(l+h)/2 if h else l+1
   v=summarize({k:get(m,key)for k,m in maps.items()},key,'controlled',PLAN['dev'])
   bounds.append(dict(rule=r,lower_inclusive=l,upper_exclusive=h,**{a:v['scores'][a]['ba']for a in NETS},**{a+'_accepted':v['scores'][a]['k']for a in NETS},margin=v['delta'],qualified=v['pass_dev']))
 csvfile('controlled_intervals',bounds)
 csvfile('summary',metrics);csvfile('trajectories',rows);csvfile('decisions',events);csvfile('paired',paired)
 csvfile('screen',[dict(rule=g['rule'],tier=g['tier'],lambda_P3=g['lam'],state=g['state'],**{ds['dataset']:ds['delta']for ds in g['scores']},min_margin=g['floor'])for g in grid])
 proof=RUN/'conclusion.json'
 proofs={d:load(RUN/(d+'.json'))for d in DOM if (RUN/(d+'.json')).exists()}
 payload=dict(summary=allstats,screen=grid,win=chosen,plan=PLAN,signature=signature(),count=len(rows),n_events=len(events),verified=validate,
    reused=sum(v['source_type']!='new_branch'for v in rows),retrained=sum(v['source_type']=='new_branch'for v in rows),proofs=proofs,
    fresh_n=len(list(RUN.glob('*/sealed.json'))),conclusion=load(proof)if proof.exists()else None,old_n=len(list(OLDOUT.glob('*/p3.json'))))
 write(R/'audit.json',payload)
 if validate:write(R/'verified.json',payload)
 print('checked',validate,len(rows),len(events),payload['reused'],payload['retrained'],len(bounds),flush=True)
 return payload
if __name__=='__main__':build('--verify'in sys.argv)
