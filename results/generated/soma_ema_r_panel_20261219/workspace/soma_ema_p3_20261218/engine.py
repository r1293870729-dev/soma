"""Counterfactual with branch validation. Existing inputs always remain read-only."""
from pathlib import Path
import os,sys,hashlib,json,math,statistics,csv,time
WORK=Path(__file__).resolve().parent
PLAN=json.loads((WORK/'protocol/plan.json').read_text())
BASE=WORK.parent/PLAN['base']
sys.path.insert(0,str(BASE))
from audit_selected import check_headers,load,sha,sched
from policies import H,detect
OLD=BASE/'core/results/dev'
OUT=WORK/'outputs'
NETS=['ema_R','periodic','random']
from functools import lru_cache
def write(p,x):
 p.parent.mkdir(exist_ok=True,parents=True)
 tmp=p.with_name(p.name+'.tmp'+str(os.getpid()))
 tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':')))
 tmp.replace(p)
def percentile(vals,alpha):
 return sorted(vals)[math.ceil(alpha*len(vals))-1]
with (BASE/'configs/off_event.csv').open()as f:
 cal=list(csv.DictReader(f))
S2=percentile([max(float(x['rise']),float(x['fall'])) for x in cal],.999)
assert abs(percentile([float(x['rise'])for x in cal],.999)-H)<1e-10
def layout(s):
 if s in PLAN['dev']:return load(BASE/'configs/plan.json')['layouts'][str(s)]
 assert s in PLAN['holdout']
 return [lo+int(hashlib.sha256(f'r12-locked-{s}-{k}'.encode()).hexdigest(),16)%301 for k,lo in enumerate([851,1851])]
def signalname(mode,delay):return mode+str(delay)
class Online:
 def __init__(self,mode,delay):
  self.delay=delay;self.sides=mode;self.next=610-delay;self.armed=True;self.pending=None
 def tick(self,r):
  t=len(r)
  if t%10 or t<610-self.delay or t>2800:return
  if self.pending:
   if self.pending[0]==t:
    x=self.pending;self.pending=None;self.next=t+320-self.delay;return x
   return
  if t>2800-self.delay:return
  v=detect(r);up=v['score'];down=(v['median']-max(v['first'],v['last']))/v['scale']
  score=max(up,down) if self.sides=='both' else up
  if score<=(S2 if self.sides=='both' else H):
   self.armed=True;return
  if t<self.next or not self.armed:return
  self.armed=False
  z=(t+self.delay,t,'fall' if down>up and self.sides=='both' else 'rise',score)
  if self.delay:self.pending=z
  else:self.next=t+320;return z
def decisions(rows,mode,delay):
 a=Online(mode,delay);ev=[]
 for t in range(610-delay,2801,10):
  z=a.tick(rows[:t])
  if z:ev.append(z)
 return ev
def signature():
 return hashlib.sha256((''.join(sha(f) for f in [WORK/'engine.py',WORK/'protocol/plan.json',BASE/'configs/frozen.json',BASE/'core/registry.json'])).encode()).hexdigest()
def prep():
 global st,design,obs,train,init,step,duel,Stream,digest,checkpoint,evaluate,torch
 import streams as st, design, data
 from streams import make_obs as obs,init,step,Stream
 from design import Train as train,torch
 from run9 import duel
 from common import digest,checkpoint
 from assess import evaluate
 st.OUT=WORK/'work_units';st.STA=WORK/'cache'
 data.ROOT=WORK/'local'
 (data.ROOT/'data_cache').mkdir(exist_ok=True,parents=True)
 assert design.C['model']['beta_kl']==.01 and design.C['optimizer']['lr']==.001
 assert design.C['datasets']['dsprites']['likelihood']=='gaussian'
 st.P['layouts'].update({str(s):layout(s)for s in PLAN['holdout']})
def clean(e):
 return {k:e[k] for k in ['t','unit_cost','net_before_penalty','warm_idx','max_jump','banks','pre','child','local_null','init','new_width']}
def ratio(e):
 assert e['unit_cost']>0 and e['net_before_penalty']==min(e['pre']['J'],e['local_null']['J'])-e['child']['J']
 return e['net_before_penalty']/e['unit_cost']
def desc(e):
 return dict(at=e['t'],g=e['net_before_penalty'],u=e['unit_cost'],ratio=ratio(e),keep=bool(e['grow']))
def note(*args):print(time.strftime('%H:%M:%S'),*args,flush=True)
class Experiment:
 def __init__(self,f,s):
  self.f=f;self.s=s;self.now=OUT/(f+'_'+str(s));self.d=None
  self.now.mkdir(exist_ok=True,parents=True)
  self.old=OLD/f'{f}_{s}_d4'
  self.candidates=[];self.seen=set();self.ref=None;self.pool=None
  if self.s in PLAN['dev']:
   self.meta=load(self.old/'complete.json');assert self.meta['stamp']==sha(BASE/'core/registry.json')
   for a in NETS:self.add(self.old/(a+'.json'),True)
  for file in sorted(self.now.glob('b_*.json')):
   if file.with_name('probe_'+file.name).exists():self.add(file,False)
 def add(self,file,original):
  x=load(file);q=file.with_name('probe_'+file.name);z=load(q)
  if file in self.seen:return
  assert sha(file)==z['raw_sha'] and sha(file.with_suffix('.pt'))==x['sha'] and digestcheck(x,z)
  if original:
   assert self.meta['probes'][file.stem]==sha(q)and self.meta['probe_hash']==z['probe_hash']
   assert file.stem!='ema_R' or [v[0]for v in decisions(x['rows'],'up',100)]==[v['t']for v in x['edits']]
  else:assert x['lock']==signature()
  assert x['seed']==self.s and x['family']==self.f and x['width']==4 and len(x['rows'])==3000
  assert x['steps']==3000+20*len(x['edits'])
  assert all(abs(e['max_jump'])<1e-5 and e['warm_rows']==e['eval_rows']==512 for e in x['edits'])
  base=(x['init'],x['order'],z['probe_hash'])
  if self.ref is None:self.ref=base
  assert base==self.ref
  self.candidates.append((file,x,z));self.seen.add(file)
 def setup(self):
  if self.d:return self.d
  if 'Stream' not in globals():prep()
  self.d=Stream(self.f,self.s,4);d=self.d;d.p=self.now
  if d.ds!='controlled':assert design.DEVICE=='mps' and torch.backends.mps.is_available() and d.a.partition['physical_identity_cross_role_overlap']==0
  else:assert design.DEVICE=='cpu'
  bp={j:d.probe(j)for j in range(3+int(d.ds=='controlled'))}
  ids={r:set(i for b in bp.values()for i in b[r]['ids'])for r in st.ROLES}
  assert all(not ids[u]&ids[v]for u in st.ROLES for v in st.ROLES if u!=v)
  h=digest([{r:[b[r]['ids'],b[r]['labels'].tolist(),b[r]['x']] for r in st.ROLES} for b in bp.values()])
  if self.ref:assert self.ref[2]==h
  self.pool=(bp,[d.valid(j)for j in range(3)],h)
  return d
 def match(self,x,mode,delay,schedule,lam):
  ev=x['edits']
  if not all(bool(e['grow'])==(ratio(e)>lam) for e in ev):return False
  tt=[v['t'] for v in ev]
  if schedule!=None:return tt==schedule
  return tt==[v[0]for v in decisions(x['rows'],mode,delay)]
 def lookup(self,arm,mode,delay,n,lam):
  schedule=None if arm=='ema_R' else sched(n,arm,self.s,self.f)
  for item in self.candidates:
   if self.match(item[1],mode,delay,schedule,lam):return self.payload(item,mode,delay,schedule)
  return self.new(arm,mode,delay,schedule,lam)
 def payload(self,item,mode,delay,schedule):
  path,x,q=item
  events=[desc(v)for v in x['edits']]
  if schedule==None:
   for e,z in zip(events,decisions(x['rows'],mode,delay)):
    e.update(confirm=z[1],direction=z[2],score=z[3])
  return dict(source=str(path.relative_to(WORK.parent)),hash=sha(path),probe=sha(path.with_name('probe_'+path.name)),model=x['model'],init=x['init'],order=x['order'],probe_id=q['probe_hash'],events=events,BA=q['BA'],MSE=q['mse'],tasks=q['tasks'])
 def new(self,arm,mode,delay,schedule,lam):
  note('train',self.f,self.s,arm,mode,delay,schedule,'lower',lam)
  d=self.setup();m,o=init(d);initial=digest(m.pack())
  if self.ref:assert initial==self.ref[0]
  tr=train(m,o);ob=obs(d);r=[];ed=[];alarm=Online(mode,delay)
  ref=self.candidates[0][1] if self.candidates else None
  same_first=True
  for t in range(1,3001):
   r.append(step(d,tr,ob,t))
   if t%10:continue
   req=alarm.tick(r) if schedule==None else ((t,None,arm,None)if t in schedule else None)
   if not req:continue
   child,hold,e=duel(d,tr,t,len(ed)+1)
   keep=ratio(e)>lam
   if ref and same_first:
    ix=len(ed)
    if ix<len(ref['edits']) and t==ref['edits'][ix]['t']:
     other=ref['edits'][ix]
     assert clean(other)==clean(e),(t,'edit mismatch')
     assert ref['rows'][:t]==r,(t,'prefix mismatch')
     if keep!=bool(other['grow']):same_first=False
    else:same_first=False
   e.update(grow=keep,alarm=req[1],reason=req[2],score=req[3],cut=e['unit_cost']*lam,ratio=ratio(e))
   tr=child if keep else hold
   ob.clear_window();ed.append(e);del child,hold
   note('decision',d.name,arm,t,e['net_before_penalty'],keep)
  assert tr.steps==3000+len(ed)*20
  assert len(tr.m.cids)==4+sum(e['grow']for e in ed)
  tag='b_'+'_'.join(str(v['t'])+('g'if v['grow']else'h')for v in ed)
  raw=self.now/(tag+'.json');pt=raw.with_suffix('.pt')
  model=tr.m.pack();checkpoint(pt,model)
  x=dict(lock=signature(),seed=d.seed,family=d.fam,ds=d.ds,width=4,steps=tr.steps,device=design.DEVICE,rows=r,edits=ed,mask=''.join('1'if e['grow']else'0'for e in ed),init=initial,order=digest([v['order']for v in r]),model=digest(model),sha=sha(pt),simulation_lower=lam)
  assert self.match(x,mode,delay,schedule,lam)
  if self.ref:assert x['order']==self.ref[1]
  write(raw,x);evaluate(d,tag,*self.pool,signature(),sha(BASE/'assess.py'))
  self.add(raw,False)
  return self.payload(self.candidates[-1],mode,delay,schedule)
def digestcheck(x,z):
 return x['model']==z['model'] and z['scorer']==sha(BASE/'assess.py') and abs(statistics.fmean(z['tasks'].values())-z['BA'])<1e-9
def group(ex,mode,delay,lower):
 pack={}
 for arm in NETS:
  n=None if arm=='ema_R' else len(pack['ema_R']['events'])
  q=ex.lookup(arm,mode,delay,n,lower)
  assert n is None or len(q['events'])==n
  assert all(e['keep']==(e['ratio']>lower) for e in q['events'])
  pack[arm]=q
 return pack
def paths(ex,mode,delay):
 filename=ex.now/(mode+str(delay)+'.json')
 if filename.exists() and load(filename).get('stamp')==signature():return
 start=0.;segs=[]
 for loop in range(1000):
  pk=group(ex,mode,delay,start)
  upper=min((v['ratio']for a in NETS for v in pk[a]['events']if v['keep']),default=None)
  segs.append(dict(lower=start,upper=upper,arms=pk))
  if upper==None:break
  assert upper>start;start=upper
 else:raise ValueError('branch enumeration')
 write(filename,dict(stamp=signature(),family=ex.f,seed=ex.s,mode=mode,delay=delay,intervals=segs))
 note('complete',ex.f,ex.s,mode,delay,len(segs))
if __name__=='__main__':
 check_headers()
 e=Experiment(sys.argv[1],int(sys.argv[2]))
 for key in sys.argv[3:]:
  m='both' if key.startswith('both')else 'up'
  paths(e,m,int(key[len(m):]))
