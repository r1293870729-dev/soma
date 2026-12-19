"""Gate after the natural number of alarms. A control schedule can only see N and its own fixed RNG seed."""
import sys,random,time,math,os,hashlib,json,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from unified import *
from policies import detect
CONF=HERE/'registry.json'
NARMS=('ema_R','periodic','random')
def register(make=False):
 if make:
  assert not CONF.exists()
  chosen=read(root/'results/choice.json');assert chosen['pack']=='b0' and chosen['rule']=='up100'
  s=dict(pack='b0',rule='up100',plan=seal(),chosen=sha(root/'results/choice.json'),runner=sha(Path(__file__)),
       time=time.time(),trigger='One admission per new run above H. First eligible detection step 510; last 2700. Zero fallbacks. Wait 100. Use 220 wholly post-edit steps before next detection so no old pre-edit history; require a return below the threshold before starting the next alarm. No per-stage cap.',
       controls='Only N is transferred. N includes rejections. Independent seeded random uniform over size N subsets of the admissible lattice with spacing >=320. Regular centered equidistant checks on same [610,2800] lattice. Both skip all actions when N=0.',
       gate='Use G>0 for each proposal. K1, d4+4, P3 multiplier zero. Keep the equally warmed unchanged branch on rejection. Never replenish. Total candidate + hold updates 40N in addition to base 3000. Deployment path 3000 + 20N. Actual measured edit time inclusive of memory and synchronization.',
       strata=['dev','check'],seeds={'dev':P['seeds'],'check':P['confirm']},
       outcome='Same task-macro final BA, average the two controlled renderers within seed. Timing comparison conditioned on full-run N, not a deployable baseline. Paired sign tests descriptive. No additional tuning or selection. Log every group incl. zero opportunities.')
  save(CONF,s)
 reg=read(CONF)
 assert reg['plan']==seal() and reg['runner']==sha(Path(__file__)) and reg['chosen']==sha(root/'results/choice.json')
 return sha(CONF)
def schedule(n,policy,fixed_seed):
 assert n in range(8) and policy in NARMS[1:]
 if n==0:return []
 if policy=='periodic':
  gap=max(32,220//n)
  low=(220-gap*(n-1))//2
  idx=[low+j*gap for j in range(n)]
 else:
  base=sorted(random.Random(fixed_seed).sample(range(220-31*(n-1)),n))
  idx=[v+31*j for j,v in enumerate(base)]
 out=[610+10*i for i in idx]
 assert min(out)>=610 and max(out)<=2800 and all(v-u>=320 for u,v in zip(out,out[1:]))
 return out
class Natural:
 def __init__(self):
  self.earliest=510;self.request=None;self.armed=True
 def tick(self,r):
  t=len(r)
  if t%10 or t<510 or t>2800:return None
  if self.request is not None:
   if t==self.request['at']:
    req=self.request;self.request=None;self.earliest=t+220
    return req
   return None
  if t>2700:return None
  z=detect(r)
  if not z['exceeds']:self.armed=True
  if z['exceeds']and self.armed and t>=self.earliest:
   self.request=dict(signal=t,score=z['score'],at=t+100)
   self.armed=False
  return None
def sync():
 if DEVICE=='mps':torch.mps.synchronize()
def train(d,arm,schedule_for_arm,stamp):
 raw=d.p/(arm+'.json')
 if raw.exists():
  out=read(raw);assert out['lock']==stamp and out['sha']==sha(d.p/(arm+'.pt')) and out['schedule']==schedule_for_arm
  return len(out['edits'])
 assert (arm=='ema_R')==(schedule_for_arm is None)
 m,o=init(d);initial=digest(m.pack());tr=Train(m,o);obs=make_obs(d)
 alarm=Natural() if arm=='ema_R'else None
 rows=[];edits=[];started=time.perf_counter()
 for t in range(1,3001):
  rows.append(step(d,tr,obs,t))
  if t%10:continue
  if alarm:request=alarm.tick(rows)
  else:request=dict(signal=None,score=None,at=t) if t in schedule_for_arm else None
  if not request:continue
  sync();before=time.perf_counter()
  child,hold,ev=duel(d,tr,t,len(edits)+1)
  assert ev['cut']==0.
  accepted=ev['net_before_penalty']>0.
  tr=child if accepted else hold
  del child,hold
  obs.clear_window()
  sync()
  edits.append(dict(ev,grow=accepted,alarm=request['signal'],score=request['score'],edit_seconds=time.perf_counter()-before))
  print(time.strftime('%H:%M:%S'),d.p.name,arm,t,accepted)
 sync();elapsed=time.perf_counter()-started
 n=len(edits);accepted=sum(x['grow']for x in edits)
 assert tr.steps==3000+20*n and len(tr.m.cids)==d.w+accepted
 if arm!='ema_R':assert [v['t']for v in edits]==schedule_for_arm
 model=SOMA.unpack(tr.m.pack()).pack()
 checkpoint(d.p/(arm+'.pt'),model)
 save(raw,dict(lock=stamp,ds=d.ds,family=d.fam,seed=d.seed,width=d.w,arm=arm,init=initial,device=DEVICE,schedule=schedule_for_arm,order=digest([v['order']for v in rows]),steps=tr.steps,
   rows=rows,edits=edits,mask=''.join(str(int(e['grow']))for e in edits),accepted=accepted,final_dim=8+accepted,model=digest(model),sha=sha(d.p/(arm+'.pt')),
   ledger=dict(main_steps=3000,deployed_extra=20*n,all_extra_updates=40*n,extra_update_examples=2560*n,acceptance_inference_examples=1536*n,jump_inference_examples=64*n,edit_seconds=sum(e['edit_seconds']for e in edits),loop_seconds=elapsed)))
 return n
def evaluate_set(d,stamp,n):
 assert DEVICE in ('cpu','mps')
 bags={j:d.probe(j)for j in range(3+int(d.ds=='controlled'))};val=[d.valid(j)for j in range(3)]
 ids={r:set(v for B in bags.values()for v in B[r]['ids'])for r in ROLES}
 for r in ROLES:
  assert all(not ids[r]&ids[s]for s in ROLES if r!=s)
  assert all(len(B[r]['ids'])==len(set(B[r]['ids']))==C['probe_roles'][r]for B in bags.values())
 h=digest([{r:[B[r]['ids'],B[r]['labels'].tolist(),B[r]['x']]for r in ROLES}for B in bags.values()])
 models=[];checks={}
 for a in NARMS:
  x=read(d.p/(a+'.json'));assert len(x['edits'])==n
  if a=='ema_R':
   monitor=Natural();calls=[]
   for i in range(510,2801,10):
    v=monitor.tick(x['rows'][:i])
    if v:calls.append(v)
   assert [(e['signal'],e['at'])for e in calls]==[(e['alarm'],e['t']) for e in x['edits']]
  assert x['accepted']==sum(ev['net_before_penalty']>0 for ev in x['edits'])
  models.append(x)
  path=d.p/('probe_'+a+'.json')
  if not path.exists():evaluate(d,a,bags,val,h,stamp,sha(root/'assess.py'))
  z=read(path)
  assert z['probe_hash']==h and z['raw_sha']==sha(d.p/(a+'.json')) and z['model']==x['model'] and z['lock']==stamp
  checks[a]=sha(path)
 assert len({m['order']for m in models})==len({m['init']for m in models})==1
 if n==0:assert len({m['model']for m in models})==1
 else:
  for j in range(n):
   assert len({x['edits'][j]['warm_idx'] for x in models})==1
  cut=min(m['edits'][0]['t']for m in models)
  assert all(max(abs(r['mse']-q['mse'])for r,q in zip(m['rows'][:cut],models[0]['rows'][:cut]))<1e-5 for m in models)
 save(d.p/'complete.json',dict(stamp=stamp,n=n,probes=checks,probe_hash=h,order=models[0]['order'],edges=d.edges,init=models[0]['init'],split=d.data))
def run(ds):
 stamp=register();assert DEVICE==('cpu' if ds=='controlled' else 'mps')
 assert C['model']['beta_kl']==.01 and C['optimizer']['lr']==.001 and H==6.961766684440559
 for mode,seeds in read(CONF)['seeds'].items():
  for seed,fam in product(seeds,DOMAINS[ds]):
   p=HERE/'results'/mode/f'{fam}_{seed}_d4'
   if (p/'complete.json').exists():
    assert read(p/'complete.json')['stamp']==stamp
    continue
   p.mkdir(parents=True,exist_ok=True)
   d=Stream(fam,seed,4);d.p=p
   fixed_seed=seed_for('matched-natural-R-v1',fam,seed,'time')
   print(time.strftime('%H:%M:%S'),mode,ds,p.name,'start',flush=True)
   n=train(d,'ema_R',None,stamp)
   save(p/'count.json',dict(N=n))
   for a in NARMS[1:]:
    appointments=schedule(read(p/'count.json')['N'],a,fixed_seed)
    assert train(d,a,appointments,stamp)==n
   evaluate_set(d,stamp,n)
   print(time.strftime('%H:%M:%S'),mode,p.name,'MATCHED',n,flush=True)
   del d;gc.collect()
   if DEVICE=='mps':torch.mps.empty_cache()
if __name__=='__main__':
 if sys.argv[1]=='seal':
  for n in range(8):
   for i in range(1000):
    for a in NARMS[1:]:assert len(schedule(n,a,i))==n
  print(register(True))
 else:
  for ds in sys.argv[1:]:run(ds)
  print('MATCHED END')

