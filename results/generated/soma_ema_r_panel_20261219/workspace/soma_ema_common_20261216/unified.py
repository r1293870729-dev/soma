"""Unlabelled EMA-R protocol. Prefix sharing includes models, optimizer and reference."""
from run9 import *
from policies import detect
from assess import evaluate
from statistics import fmean
from itertools import product
from collections import defaultdict
import os
CAND=list(P['rules']);COMP=['periodic','random']
DOMAINS={'controlled':['product_fourier','mixed_harmonics'],'cifar':['cifar'],'dsprites':['dsprites'],'shapes3d':['shapes3d']}
def seal(create=False):
 name=root/'configs/frozen.json'
 if create:
  assert not name.exists()
  files=[*root.glob('**/*.py'),*root.glob('source/*.json'),root/'core/reference/configs/run.json',root/'configs/plan.json',root/'configs/threshold.json',root/'configs/off_event.csv']
  save(name,dict(at=time.time(),files={str(x.relative_to(root)):sha(x)for x in files}))
 for k,h in read(name)['files'].items():assert sha(root/k)==h,k
 return sha(name)
def rule(a,rows,slot):
 t=len(rows);lo,hi=SLOTS[slot]
 if t<lo:return None
 assert t<=hi and t%10==0 and slot in (0,1)
 cfg=P['rules'][a];start=t-cfg['wait']
 if start>=lo:
  v=detect(rows[:start])
  down=(v['median']-max(v['first'],v['last']))/v['scale']
  score=v['score'] if cfg['side']=='up' else max(down,v['score'])
  if score>H:
   return dict(t=t,signal_at=start,reason=('rise'if v['score']>H else 'fall'),score=score)
 if t==hi:return dict(t=t,signal_at=None,reason='deadline',score=None)
def event(a,rows,s,k):
 t=len(rows)
 if a in COMP:
  if t==target(s,k,a):return dict(t=t,reason=a,score=None,signal_at=None)
  return
 return rule(a,rows,k)
def clocks(z,a):
 ret=[]
 for t in range(510,2801,10):
  if len(ret)==2:break
  u=event(a,z['rows'][:t],z['seed'],len(ret))
  if u:ret.append(u)
 assert [v['t'] for v in ret]==[e['t']for e in z['edits']]
 return ret
def label_path(edits):return 'w'+'_'.join(str(i['t'])for i in edits)
def work(d,policies,stamp):
 m,o=init(d);ini=digest(m.pack());notes={}
 jump=float((predict(m,d.online(1)[0][:32])-predict(initialize(d.ds,d.seed),d.online(1)[0][:32])).abs().max())
 assert jump<1e-5
 def branch(tr,obs,rows,edits,keys):
  if len(edits)==2:
   label=label_path(edits);raw=d.p/(label+'.json')
   if not raw.exists():
    for t in range(len(rows)+1,3001):rows.append(step(d,tr,obs,t))
    assert tr.steps==3040 and len(tr.m.cids)==d.w+2
    model=SOMA.unpack(tr.m.pack()).pack()
    checkpoint(d.p/(label+'.pt'),model)
    save(raw,dict(lock=stamp,ds=d.ds,family=d.fam,seed=d.seed,width=d.w,steps=tr.steps,init=ini,order=digest([r['order']for r in rows]),
       arm=label,device=DEVICE,mask='11',edits=edits,rows=rows,model=digest(model),sha=sha(d.p/(label+'.pt'))))
   data=read(raw)
   assert data['init']==ini and data['lock']==stamp and data['sha']==sha(d.p/(label+'.pt'))
   assert data['rows'][:len(rows)]==rows and data['edits']==edits
   for a in keys:notes[a]=dict(tag=label,raw=sha(raw),requests=clocks(data,a))
   print(time.strftime('%H:%M:%S'),d.p.name,label,keys,flush=True)
   return
  k=len(edits)
  for t in range(len(rows)+1,SLOTS[k][1]+1):
   rows.append(step(d,tr,obs,t))
   if t%10 or t<SLOTS[k][0]:continue
   req=[a for a in keys if event(a,rows,d.seed,k)]
   if not req:continue
   child,hold,ev=duel(d,tr,t,k+1);del hold
   childobs=make_obs(d);childobs.load(obs.pack());childobs.clear_window()
   ev['grow']=True
   rest=[a for a in keys if a not in req]
   branch(child,childobs,list(rows),edits+[ev],req)
   del child,childobs
   if not rest:return
   keys=rest
  raise RuntimeError('A compulsory opportunity went unused')
 branch(Train(m,o),make_obs(d),[],[],policies)
 assert set(notes)==set(policies)
 save(d.p/'trained.json',dict(lock=stamp,items=notes,init=ini,jump=jump,edges=d.edges,split=d.data))
def measure(d,stamp):
 z=read(d.p/'trained.json');assert z['lock']==stamp
 bags={j:d.probe(j)for j in range(3+int(d.ds=='controlled'))}
 val=[d.valid(j)for j in range(3)]
 ids={r:set(v for B in bags.values() for v in B[r]['ids'])for r in ROLES}
 for r in ROLES:
  assert all(not ids[r]&ids[s]for s in ROLES if r!=s)
  assert all(len(B[r]['ids'])==len(set(B[r]['ids']))==C['probe_roles'][r]for B in bags.values())
 h=digest([{r:[B[r]['ids'],B[r]['labels'].tolist(),B[r]['x']] for r in ROLES}for B in bags.values()])
 code=sha(root/'assess.py');out={};order=None
 for k,v in z['items'].items():
  a=v['tag'];dest=d.p/('probe_'+a+'.json')
  if not dest.exists():evaluate(d,a,bags,val,h,stamp,code)
  p=read(dest);raw=d.p/(a+'.json');m=read(raw)
  if order is None:order=m['order']
  assert order==m['order'] and z['init']==m['init'] and m['model']==p['model']
  assert m['sha']==sha(d.p/(a+'.pt'))and p['probe_hash']==h and p['scorer']==code and v['raw']==sha(raw)==p['raw_sha']
  assert v['requests']==clocks(m,k) and len(m['rows'])==3000 and m['steps']==3040
  assert abs(p['BA']-fmean(p['tasks'].values()))<1e-9
  out[k]=dict(BA=p['BA'],mse=p['mse'],tasks=p['tasks'],probe=sha(dest),**v)
 save(d.p/'done.json',dict(lock=stamp,arms=out,probe_hash=h,order=order,trained=sha(d.p/'trained.json')))
def study(stage,pack,ds,policies):
 stamp=seal();cfg=P['packs'][pack]
 assert DEVICE==('cpu'if ds=='controlled' else 'mps')
 if DEVICE=='mps':assert torch.backends.mps.is_available()
 C['model']['beta_kl']=cfg['kl'];C['optimizer']['lr']=cfg['lr']
 seeds=P['seeds'] if stage=='dev' else P['confirm']
 dest=OUT/stage/pack/ds;dest.mkdir(parents=True,exist_ok=True)
 cpu_table=[]
 for s,f in product(seeds,DOMAINS[ds]):
  u=dest/f'{f}_{s}'
  u.mkdir(parents=True,exist_ok=True)
  if not (u/'done.json').exists():
   print(time.strftime('%H:%M:%S'),stage,pack,ds,s,f,'start',flush=True)
   d=Stream(f,s,cfg['dc']);d.p=u
   if not (u/'trained.json').exists():work(d,policies+COMP,stamp)
   measure(d,stamp);del d
   gc.collect()
   if DEVICE=='mps':torch.mps.empty_cache()
  z=read(u/'done.json')
  assert z['lock']==stamp and set(z['arms'])==set(policies+COMP) and z['trained']==sha(u/'trained.json')
  cpu_table.append((s,f,z['arms']))
 result={}
 for a in policies+COMP:
  vals=[fmean(v[a]['BA']for sd,f,v in cpu_table if sd==s)for s in seeds]
  result[a]=dict(BA=fmean(vals),seeds=vals)
 for a in policies:
  result[a]['margin']=result[a]['BA']-max(result[x]['BA']for x in COMP)
 save(dest/'metrics.json',dict(lock=stamp,data=result,seeds=seeds))
if __name__=='__main__':
 if sys.argv[1]=='seal':print(seal(True))
 else:study(sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4].split(','))

