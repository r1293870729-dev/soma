"""Offline read-only probe re-fitting after each replayed triplet is validated."""
from runtime import *
def measure(c,lock,tmp):
 from common import digest,C,np,torch
 from model import SOMA
 from streams import ROLES
 from probes import fit_head
 import design,math
 assert design.DEVICE=='cpu'
 f=group_id(c);work=ROOT/'raw'/f;dest=ROOT/'score'/f;dest.mkdir(parents=True,exist_ok=True)
 raw=read(work/'done.json');assert raw['lock']==lock and raw['case']==f
 assert all(raw['terminal'][a]==c['arms'][a]['model']for a in arms)
 d=prepare(c,tmp)
 bags={j:d.probe(j) for j in range(3+int(d.ds=='controlled'))}
 ids={r:set(i for b in bags.values()for i in b[r]['ids'])for r in ROLES}
 assert all(not ids[u]&ids[v]for u in ROLES for v in ROLES if u!=v)
 assert all(len(b[r]['ids'])==len(set(b[r]['ids']))==C['probe_roles'][r]for r in ROLES for b in bags.values())
 ph=digest([{r:[b[r]['ids'],b[r]['labels'].tolist(),b[r]['x']]for r in ROLES}for b in bags.values()])
 assert ph==c['role']
 res={};start=time.monotonic()
 for h,entry in raw['store'].items():
  snap=work/entry['file'];cache=dest/(h+'.json')
  assert sha(snap)==entry['sha']
  if cache.exists():
   record=read(cache);assert record['lock']==lock and record['hash']==h and record['pool']==ph
   res[h]=record['scores'];continue
  st=checkpoint_load(snap);assert digest(st)==h
  model=SOMA.unpack(st).eval()
  assert digest(model.pack())==h and len(model.cids)+4==entry['dim']
  tasks=[r for r in d.defs if r[1]+1<=entry['stage']-int(entry['k']==0)]
  stats={};feats={}
  for name,stage,col,n in tasks:
   j=3 if name=='S3_branch'else stage
   X=bags[j]
   if j not in feats:
    z={}
    with torch.no_grad():
     for role in ROLES:
      arr=[model.encode(x)for x in X[role]['x'].split(64)]
      z[role]=torch.cat([torch.cat([a[0]for a in arr]).double(),torch.cat([a[2]for a in arr]).double()],1)
    feats[j]=z
   y={r:torch.from_numpy(np.asarray(X[r]['labels'][:,col],dtype=np.int64).copy())for r in ROLES}
   val,w=fit_head(feats[j],y,list(range(n)),C['probe_head'])
   x=(feats[j]['probe-test']-w['mean'])/w['std']
   pred=(x@w['weight']+w['bias']).argmax(1).numpy()
   cm=np.bincount(n*y['probe-test'].numpy()+pred,minlength=n*n).reshape(n,n)
   counts=cm.sum(1);hits=cm.diagonal()
   assert counts.sum()==512 and counts.min()>0
   ba=100*statistics.fmean((hits/counts).tolist())
   assert abs(ba-100*val['balanced_accuracy'])<1e-9 and math.isfinite(val['validation_cross_entropy'])
   stats[name]=dict(BA=ba,support=counts.tolist(),hits=hits.tolist(),l2=val['selected_l2'],head=digest(w),phase=stage+1)
  assert digest(model.pack())==h and len(stats)==len(tasks)
  save(cache,dict(lock=lock,hash=h,pool=ph,entry=entry,scores=stats))
  res[h]=stats
  if len(res)%5==0:log('progress',f,len(res),'/',len(raw['store']))
 assert set(res)==set(raw['store'])
 save(dest/'done.json',dict(lock=lock,case=f,pool=ph,raw=sha(work/'done.json'),scores=res,duration=time.monotonic()-start))
 log('SCORED',f,len(res),round(time.monotonic()-start))
def unit(key):
 lock=register()
 case=next(c for c in plan()['cases']if group_id(c)==key)
 if ready(ROOT/'score'/key/'done.json',lock):return
 with tempfile.TemporaryDirectory(dir=ROOT/'temp')as path:measure(case,lock,Path(path))
if __name__=='__main__':unit(sys.argv[1])
