"""Offline matched recovery statistics. Never imported by trainer, editor or probe fitter."""
from assets import *
from collections import defaultdict,Counter
from statistics import fmean as mean,median
import math,random
from page import render
small=1e-9
selectors=['old','new','gap','seen']
metrics=['base','deficit','area','old_auc','new_auc','seen_auc','gap500','peak','window_updates','window_held_updates','window_keeps','requests','old500','new500','seen500']
def group(rows,cols):
 k=defaultdict(list)
 for v in rows:k[tuple(v[x] for x in cols)].append(v)
 return k
def aggregate(rows,cols,fields):
 out=[]
 for key,vs in group(rows,cols).items():
  r=dict(zip(cols,key))
  for field in fields:
   vals=[x[field]for x in vs if x[field]is not None]
   assert not vals or len(vals)==len(vs)
   r[field]=mean(vals)if vals else None
  out.append(r)
 return out
def area(series,name):
 points=[(x['k'],x[name])for x in series if x[name]is not None]
 assert len(points)>1 and points[-1][0]==500 and points[0][0]in (0,1)
 a=sum((v+w)*.5*(j-i)for (i,v),(j,w)in zip(points,points[1:]))
 return a,a/(points[-1][0]-points[0][0])
def recovery(series,delta):
 a=[(x['k'],x['gap'])for x in series if x['k']and x['k']%50==0]
 assert [t for t,v in a]==list(range(50,501,50))
 onset=next((j for j in range(1,len(a))if min(a[j-1][1],a[j][1])>delta),None)
 if onset is None:return dict(state='no_sustained_drop',confirm=None,recovered_at=None,lag=None)
 confirm=a[onset][0]
 restored=next((a[j][0]for j in range(onset+2,len(a))if max(a[j-1][1],a[j][1])<=delta),None)
 return dict(state='recovered'if restored else'censored',confirm=confirm,recovered_at=restored,lag=restored-confirm if restored else None)
def case_data(c,lock):
 tag=group_id(c);rp=ROOT/'raw'/tag/'done.json';sp=ROOT/'score'/tag/'done.json'
 raw=read(rp);q=read(sp)
 assert q['raw']==sha(rp) and raw['lock']==q['lock']==lock
 assert q['pool']==c['role'] and q['case']==raw['case']==tag
 assert set(q['scores'])==set(raw['store'])
 curves=[];items=[];summary=[];states=[];edit=[]
 for arm in arms:
  assert raw['terminal'][arm]==c['arms'][arm]['model']
  path=raw['checkpoints'][arm];act=raw['actions'][arm]
  for k,e in enumerate(act):
   edit.append(dict(dataset=c['dataset'],source=c['source'],seed=c['seed'],method=arm,request=k+1,t=e['at'],accepted=int(e['accepted'])))
  for j,tau in enumerate(c['edges']):
   meta=dict(dataset=c['dataset'],seed=c['seed'],source=c['source'],stage=j+2,method=arm)
   base=q['scores'][path[str(tau-1)]]
   assert all(w['phase']<j+2 for w in base.values())
   curve=[]
   for k in grid:
    t=tau-1+k;h=path[str(t)];info=raw['store'][h];z=q['scores'][h]
    assert info['stage']==j+2 and info['k']==k and info['t']==t
    old=[v for u,v in z.items() if u in base];new=[v for u,v in z.items() if u not in base]
    assert len(old)==len(base)and bool(new)==(k>0)
    tasks=[]
    for name,v in z.items():
     assert (name in base)==(v['phase']<j+2)and v['phase']<=j+2
     assert abs(v['BA']-100*mean(u/b for u,b in zip(v['hits'],v['support'])))<1e-9
     if name in base:assert v['support']==base[name]['support']
     ref=base[name]['BA']if name in base else None
     gap=max(0.,ref-v['BA'])if ref is not None else None
     items.append(dict(**meta,k=k,t=t,task=name,role='old'if name in base else'new_stage',BA=v['BA'],baseline=ref,deficit=gap,classes=len(v['hits']),L2=v['l2'],model=h))
     if ref is not None:tasks.append(gap)
    within=[e for e in act if tau<=e['at']<=t]
    row=dict(**meta,k=k,t=t,old=mean(v['BA']for v in old),new=mean(v['BA']for v in new)if new else None,
             gap=mean(tasks),seen=mean(v['BA']for v in z.values())if k else None,
             dim=info['dim'],request_count=len(within),accepted=sum(int(x['accepted']) for x in within),
             updates=40*len(within),model=h)
    curve.append(row);curves.append(row)
   assert curve[0]['gap']==0
   a,d=area(curve,'gap');last=curve[-1]
   summary.append(dict(**meta,base=curve[0]['old'],deficit=d,area=a,old_auc=area(curve,'old')[1],new_auc=area(curve,'new')[1],
                       seen_auc=area(curve,'seen')[1],gap500=last['gap'],peak=max(v['gap']for v in curve),
                       window_updates=last['updates'],window_held_updates=last['updates']/2,requests=last['request_count'],window_keeps=last['accepted'],
                       old500=last['old'],new500=last['new'],seen500=last['seen']))
   for delta in [1,2,5]:states.append(dict(**meta,threshold=delta,**recovery(curve,delta)))
 return curves,items,summary,states,edit
def contrast(rows,field,smaller=False):
 by=group(rows,['dataset','seed']);out=[]
 for (ds,s),vs in by.items():
  assert len(vs)==3
  values={x['method']:x[field]for x in vs}
  pp,rr=[(values['ema_R']-values[x])*(-1 if smaller else 1)for x in arms[1:]]
  out.append(dict(dataset=ds,seed=s,metric=field,**values,adv_periodic=pp,adv_random=rr,lead=min(pp,rr),
      first=int(min(pp,rr)>small),tied=int(abs(min(pp,rr))<=small)))
 return out
def interval(d):
 if len(d)<4:return [None,None]
 rng=random.Random(145818)
 samples=sorted(mean(rng.choices(d,k=len(d)))for j in range(10000))
 return [samples[249],samples[9749]]
def summarize(root=ROOT):
 cfg=plan();lock=sha(REG/'lock.json');sets=group(cfg['cases'],['dataset','seed']);cases=[]
 for key,seq in sets.items():
  if all((root/'score'/group_id(q)/'done.json').is_file()for q in seq):cases+=seq
 counts=dict(raw=sum((root/'raw'/group_id(q)/'done.json').exists()for q in cfg['cases']),scored=sum((root/'score'/group_id(q)/'done.json').exists()for q in cfg['cases']),total=len(cfg['cases']))
 base=dict(complete=len(cases)==len(cfg['cases']),n=len(set((x['seed'],x['dataset'])for x in cases)),counts=counts,seed_list=cfg['seeds'],ds=cfg['datasets'],time=time.strftime('%Y-%m-%d %H:%M'))
 if not cases:
  save(REPORT/'results.json',base);render(base);return
 curves=[];items=[];trans=[];states=[];edit=[]
 for c in cases:
  for dest,entries in zip([curves,items,trans,states,edit],case_data(c,lock)):dest.extend(entries)
 assert len(curves)==len(cases)*3*2*len(grid)
 assert len(trans)==len(cases)*3*2
 for k,ls in group(items,['source','seed','stage','task','k']).items():
  assert len(ls)==3 and len({i['classes']for i in ls})==1
 seeds=aggregate(trans,['dataset','seed','method'],metrics)
 by_stage=aggregate(trans,['dataset','stage','method'],metrics)
 sums=aggregate(seeds,['dataset','method'],metrics)
 pairs=[]
 for f in ['deficit','old_auc','new_auc','seen_auc','base','gap500']:
  pairs+=contrast(seeds,f,f in ['deficit','gap500'])
 matched=[v for v in pairs if v['metric']=='deficit']
 totals=[]
 if base['complete']:
  equal=aggregate(seeds,['seed','method'],metrics)
  for v in equal:v['dataset']='all'
  sums+=aggregate(equal,['dataset','method'],metrics)
  for metric in ['deficit','old_auc','new_auc','seen_auc']:
   coarse=contrast(equal,metric,metric=='deficit')
   for control in ['periodic','random']:
    l=[v['adv_'+control]for v in coarse];lo,hi=interval(l)
    totals.append(dict(metric=metric,vs=control,n=len(l),mean_adv=mean(l),wins=sum(d>small for d in l),lo=lo,hi=hi))
 common=[]
 for key,vs in group(states,['dataset','source','seed','stage','threshold']).items():
  assert len(vs)==3 and {v['method']for v in vs}==set(arms)
  per={v['method']:v for v in vs}
  common.append(dict(dataset=key[0],source=key[1],seed=key[2],stage=key[3],threshold=key[4],all_drop=int(all(r['confirm']is not None for r in vs)),all_recovered=int(all(r['state']=='recovered'for r in vs)),**{a:per[a]['recovered_at']for a in arms},**{a+'_lag':per[a]['lag']for a in arms}))
 stats=[]
 for (ds,threshold,a),values in group(states,['dataset','threshold','method']).items():
  st=Counter(x['state']for x in values)
  times=[x['recovered_at']for x in values if x['state']=='recovered']
  stats.append(dict(dataset=ds,threshold=threshold,method=a,N=len(values),no_drop=st['no_sustained_drop'],recovered=st['recovered'],censored=st['censored'],median_rec=median(times)if times else None))
 for d in [1,2,5]:
  for a in arms:
   values=[v for v in states if v['threshold']==d and v['method']==a]
   st=Counter(x['state']for x in values)
   times=[x['recovered_at']for x in values if x['state']=='recovered']
   stats.append(dict(dataset='all',threshold=d,method=a,N=len(values),no_drop=st['no_sustained_drop'],recovered=st['recovered'],censored=st['censored'],median_rec=median(times)if times else None))
 for name,rows in [('measured',curves),('task_scores',items),('transitions',trans),('states',states),('common_recovery',common),('edits',edit),('by_seed',seeds),
                   ('stage_average',by_stage),('by_dataset',sums),('paired_effects',pairs),('sensitivity',stats),('seed_intervals',totals)]:
  write_csv(REPORT/(name+'.csv'),rows)
 # Compact chart vectors, with no interpolation or time averaging.
 vectors=[]
 for (ds,sd,src,stage,a),vs in group(curves,['dataset','seed','source','stage','method']).items():
  assert [x['k']for x in vs]==grid
  vectors.append(dict(ds=ds,s=sd,f=src,j=stage,a=a,**{k:[round(x[k],6) if x[k]!=None else None for x in vs]for k in selectors+['updates']}))
 tv=[]
 for (ds,sd,src,stage,a,name,role),vs in group(items,['dataset','seed','source','stage','method','task','role']).items():
  assert [x['k']for x in vs]==(grid if role=='old'else grid[1:])
  tv.append([ds,sd,src,stage,a,name,role,([None]if role!='old'else[])+[round(x['BA'],6)for x in vs]])
 result=dict(**base,grid=grid,vectors=vectors,task=tv,summary=sums,stages=by_stage,stats=stats,common=common,pairs=matched,edits=edit,edges={group_id(c):c["edges"]for c in cases},ci=totals,models=len(cases)*3,observations=len(curves),measurements=len(items))
 save(REPORT/'results.json',result);render(result)
 print(base,flush=True)
if __name__=='__main__':summarize()
