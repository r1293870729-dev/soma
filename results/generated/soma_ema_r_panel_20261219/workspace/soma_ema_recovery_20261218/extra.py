"""Descriptive, after inspection. Kept separate from the pre-specified primary result."""
from assets import *
from statistics import mean
from collections import defaultdict
def grouped(ls,keys):
 b=defaultdict(list)
 for r in ls:b[tuple(r[k]for k in keys.split())].append(r)
 return b
def integral(rs,field):
 z=sorted((int(x['k']),float(x[field]))for x in rs)
 assert [k for k,v in z] in [grid,grid[1:]]
 return sum((b-a)*(y+x)/2 for (a,x),(b,y)in zip(z,z[1:]))/(z[-1][0]-z[0][0])
def primary_vs_others():
 data=read(REPORT/'results.json')
 assert data['complete']
 rows=csvread(REPORT/'task_scores.csv')
 allwin=[]
 for (ds,stage,task,role),rs in grouped(rows,'dataset stage task role').items():
  methods={};drop={}
  for (seed,policy),vs in grouped(rs,'seed method').items():
   bySource=grouped(vs,'source')
   assert len(bySource)==(2 if ds=='controlled'else 1)
   methods[seed,policy]=mean(integral(m,'BA')for m in bySource.values())
   if role=='old':drop[seed,policy]=mean(integral(m,'deficit')for m in bySource.values())
  seeds=sorted({x[0]for x in methods})
  assert len(seeds)==len(plan()['seeds'])
  def comp(input,mode):
   values={a:mean(input[s,a] for s in seeds)for a in arms}
   factor=-1 if mode=='gap'else 1
   def lead(s):return min(factor*(input[s,arms[0]]-input[s,a])for a in arms[1:])
   return dict(dataset=ds,stage=int(stage),task=task,role=role,measure=mode,**values,
    advantage=min(factor*(values[arms[0]]-values[a])for a in arms[1:]),strict=sum(lead(s)>1e-9 for s in seeds),ties=sum(abs(lead(s))<=1e-9 for s in seeds),N=len(seeds))
  allwin.append(comp(methods,'BA'))
  if role=='old':allwin.append(comp(drop,'gap'))
 for group in data['stages']:
  table=[r for r in allwin if (r['dataset'],r['stage'])==(group['dataset'],group['stage'])]
  for field,metric,mask in [('old_auc','BA','old'),('new_auc','BA','new_stage'),('deficit','gap','old')]:
   assert abs(mean(r[group['method']]for r in table if r['measure']==metric and r['role']==mask)-group[field])<1e-10
 write_csv(REPORT/'probe_windows.csv',allwin)
 prior=read(ROOT/'evidence/prior.json')
 cross=[]
 pairs=csvread(REPORT/'paired_effects.csv')
 for r in prior['pairs']:
  if r['sample']!='used':continue
  matched={c['metric']:c for c in pairs if c['dataset']==r['dataset']and c['seed']==r['seed']}
  assert len(matched)==6
  cross.append(dict(dataset=r['dataset'],seed=r['seed'],fastest=int(r['earliest']),best_end=int(r['BA_best']),**{'best_'+k:int(matched[k]['first'])for k in matched}))
 assert len(cross)==data['n']
 write_csv(REPORT/'paired_outcomes.csv',cross)
 save(REPORT/'extra.json',dict(probe=allwin,joined=cross))
 print('Task x transition x measure',len(allwin),'matched outcomes',len(cross))
if __name__=='__main__':primary_vs_others()
