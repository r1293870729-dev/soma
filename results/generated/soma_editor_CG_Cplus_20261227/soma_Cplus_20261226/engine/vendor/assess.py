"""Score frozen terminals on independent probe banks after the full 7-arm group is fixed."""
from run9 import *
from probes import fit_head
from statistics import fmean
def head(features,X,col,n):
 y={r:torch.from_numpy(np.array(X[r]['labels'][:,col],dtype=np.int64,copy=True))for r in ROLES}
 result,s=fit_head(features,y,list(range(n)),C['probe_head'])
 assert math.isfinite(result['validation_cross_entropy']) and 0<=result['balanced_accuracy']<=1
 return dict(BA=100*result['balanced_accuracy'],acc=100*result['accuracy'],l2=result['selected_l2'],
  ce=result['validation_cross_entropy'],support=torch.bincount(y['probe-test']).tolist(),digest=digest(s))
def evaluate(d,a,bags,validations,h,stamp,code):
 p=d.p
 data=read(p/(a+'.json'))
 assert data['lock']==stamp and data['sha']==sha(p/(a+'.pt'))
 st=cpuget(p/(a+'.pt'));m=SOMA.unpack(st).eval()
 assert not m.symmetric_grow and len(m.cids)==d.w+data['mask'].count('1') and len(m.nids)==1
 assert data['model']==digest(st)
 losses=[];tasks={};kept={};feat={};restricted={}
 with torch.no_grad():
  for v in validations:
   loss=torch.cat([(predict(m,x)-x).square().flatten(1).mean(1)for x in v.split(64)])
   losses.append(float(loss.mean()))
  for j,X in bags.items():
   feat[j]={};restricted[j]={}
   for r in ROLES:
    arr=[m.encode(x) for x in X[r]['x'].split(64)]
    c=torch.cat([v[0] for v in arr]).double();pr=torch.cat([v[2] for v in arr]).double()
    feat[j][r]=torch.cat((c,pr),1);restricted[j][r]=torch.cat((c[:,:d.w],pr),1)
 for name,j,col,n in d.defs:
  k=3 if name=='S3_branch' else j
  tasks[name]=head(feat[k],bags[k],col,n)
  kept[name]=head(restricted[k],bags[k],col,n) if len(m.cids)>d.w else tasks[name]
 assert digest(m.pack())==data['model']
 vals={k:x['BA'] for k,x in tasks.items()}
 cut={k:x['BA'] for k,x in kept.items()}
 phases={f'S{j}':fmean(v for k,v in vals.items() if k.startswith('S'+str(j))) for j in [1,2,3]}
 report=dict(arm=a,family=d.fam,seed=d.seed,dc=d.w,ds=d.ds,lock=stamp,scorer=code,probe_hash=h,
  model=data['model'],raw_sha=sha(p/(a+'.json')),BA=fmean(vals.values()),tasks=vals,
  old_coords_BA=fmean(cut.values()),old_coords_tasks=cut,stages=phases,stage_mean=fmean(phases.values()),
  raw_tasks=tasks,restricted_tasks=kept,validation=losses,mse=fmean(losses),feature_hash=digest(feat))
 save(p/('probe_'+a+'.json'),report)
 print(time.strftime('%H:%M:%S'),p.name,a,round(report['BA'],3),flush=True)
def unit(case,stamp,code):
 p=directory(*case);f=p/'trained.json'
 if not f.is_file():return False
 done=p/'complete.json'
 if done.is_file():
  c=read(done)
  assert c['lock']==stamp and c['scorer']==code and c['trained']==sha(f)
  return True
 z=read(f);assert z['lock']==stamp
 d=Stream(*case)
 assert clean(d.data)==read(p/'base.json')['data']
 bags={j:d.probe(j)for j in range(3+int(d.ds=='controlled'))}
 valid=[d.valid(j) for j in range(3)]
 ids={r:set(v for B in bags.values() for v in B[r]['ids']) for r in ROLES}
 for r in ROLES:
  assert all(not ids[r]&ids[s] for s in ROLES if r!=s)
  assert all(len(B[r]['ids'])==len(set(B[r]['ids']))==C['probe_roles'][r]for B in bags.values())
 h=digest([{r:[B[r]['ids'],B[r]['labels'].tolist(),B[r]['x']] for r in ROLES}for B in bags.values()])
 for a in LEAVES:
  assert sha(p/(a+'.json'))==z['sha'][a]
  path=p/('probe_'+a+'.json')
  if not path.is_file():evaluate(d,a,bags,valid,h,stamp,code)
  x=read(path);assert x['raw_sha']==z['sha'][a] and x['scorer']==code and x['probe_hash']==h
 save(done,dict(lock=stamp,scorer=code,trained=sha(f),probe_hash=h,probes={a:sha(p/('probe_'+a+'.json')) for a in LEAVES}))
 return True
def main():
 assert DEVICE=='cpu'
 stamp=lock();code=sha(Path(__file__))
 groups=list(cases('all'))
 while True:
  n=sum(unit(case,stamp,code)for case in groups)
  if n==len(groups)or '--watch'not in sys.argv:break
  time.sleep(20)
 print('TOTAL',n,'/',len(groups))
if __name__=='__main__':main()
