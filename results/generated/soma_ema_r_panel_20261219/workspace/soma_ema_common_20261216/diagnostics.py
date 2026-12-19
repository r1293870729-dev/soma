"""Post hoc diagnostic of the selected policy, no further training or selection."""
from audit_selected import *
def csv_rows(name):
 with (R/(name+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def diagnostics():
 tr=csv_rows('trajectories');ev=csv_rows('events')
 sw=[];changes=[];ctrl=[]
 for stage,seeds in [('check',p['confirm']),('dev',p['seeds'])]:
  for ds,fs in dslist.items():
   for mode in ('fixed','natural'):
    checks=[v for v in ev if v['mode']==mode and v['dataset']==ds and v['arm']=='ema_R'and v['split']==stage]
    lags=[];c1=[];c2=[]
    for sd in seeds:
     for f in fs:
      group=[v for v in checks if v['family']==f and int(v['seed'])==sd]
      for j,edge in enumerate(p['layouts'][str(sd)]):
       hits=[int(v['signal'])-edge for v in group if v['signal'] and 0<=int(v['signal'])-edge<=100]
       if not hits:continue
       lags.append(min(hits));(c1 if j==0 else c2).append(min(hits))
    n=len(fs)*len(seeds);sig=sum(bool(v['signal'])for v in checks)
    sw.append(dict(split=stage,dataset=ds,mode=mode,trajectories=n,opportunities=2*n,
       confirmed_0_to_100=len(lags),first_switch=len(c1),second_switch=len(c2),confirmations=sig,
       fallback=len(checks)-sig,unmatched=sig-len(lags),median_lag=statistics.median(lags)if lags else None,
       lag_min=min(lags)if lags else None,lag_max=max(lags)if lags else None))
   scores=[]
   for sd in seeds:
    subset=[v for v in tr if v['dataset']==ds and v['split']==stage and int(v['seed'])==sd and v['arm']=='ema_R']
    for f in fs:
     b=next(x for x in subset if x['family']==f and x['mode']=='fixed')
     u=next(x for x in subset if x['family']==f and x['mode']=='natural')
     a=load(D/b['path']);z=load(D/u['path'])
     first_decision=min([int(e['t']) for e in a['edits']+z['edits']]+[3000])
     assert a['rows'][:first_decision]==z['rows'][:first_decision]
     matched=b['times']==u['times']
     if matched:
      first_reject=next((e['t']for e in z['edits']if not e['grow']),3000)
      assert a['rows'][:first_reject]==z['rows'][:first_reject]
      for aa,zz in zip(a['edits'],z['edits']):
       if aa['t']>first_reject:break
       for k in ('t','net_before_penalty','banks','pre','local_null','child','warm_idx','init'):
        assert aa[k]==zz[k],(k,sd,f)
     changes.append(dict(split=stage,dataset=ds,family=f,seed=sd,matched_times=int(matched),natural_mask=z['mask'],fixed=float(b['BA']),natural=float(u['BA']),delta=float(b['BA'])-float(u['BA'])))
    fixed=fmean(float(x['BA'])for x in subset if x['mode']=='fixed')
    natural=fmean(float(x['BA'])for x in subset if x['mode']=='natural')
    scores.append(dict(split=stage,dataset=ds,seed=sd,fixed=fixed,natural=natural,delta=fixed-natural))
   ctrl+=scores
 table('switch_response',sw);table('matched_masks',changes);table('matched_seeds',ctrl)
 for r in sw:
  if r['split']=='check':print(r['dataset'],r['mode'],r['confirmed_0_to_100'],r['opportunities'],r['first_switch'],r['second_switch'],r['median_lag'])
 for d in dslist:
  x=[q['delta']for q in ctrl if q['split']=='check'and q['dataset']==d]
  print(d,'paired',sign(x))
if __name__=='__main__':diagnostics()

