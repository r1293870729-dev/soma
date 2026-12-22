"""SOMA timing comparison. Shared prefixes, one optimizer per child. No probe labels."""
from streams import *
from lag_policy import delayed
from topology import describe,unscaled
from policies import choose,H,SLOTS,target
import gc
from contextlib import contextmanager

@contextmanager
def warm_rate():
 saved=C['optimizer']['lr']
 try:
  C['optimizer']['lr']=.00025
  yield
 finally:
  C['optimizer']['lr']=saved
@torch.no_grad()
def eval_loss(m,x,pair,slot):
 losses=[]
 for j,b in enumerate(x.split(128)):
  seedtag='eval-slot-'+str(slot)
  z=noise(m,pair,seedtag,j,len(b)).to(DEVICE)
  a,info,_=objective(m,b.to(DEVICE),z)
  losses.append(torch.stack([a,info['mse']]))
 z=torch.stack(losses).mean(0)
 a,b=values(z)
 return dict(J=a,mse=b)
@torch.no_grad()
def predict(m,x):
 c,_,r,_=m.encode(x)
 return m.decode(c,r)[0]

def duel(d,tr,t,slot):
 # K=1, hence centered B and both structural readouts are zero. Pure Grow.
 parent,op=tr.snapshot()
 dc=len(parent.cids)
 assert len(parent.nids)==1
 proposal={'op':'grow','new_B_column':torch.zeros(1)}
 # Same initialization stream irrespective of request time and arm.
 child,co,mapping=construct(parent,op,proposal,d.name,slot)
 assert child.cids==list(range(1+dc)) and child.next_cid==dc+1
 assert co.s['mu_c.weight']['age'][dc].sum()==0
 assert torch.equal(co.s['mu_c.weight']['age'][:dc],op.s['mu_c.weight']['age'])
 init=digest([child.mu_c.weight[dc],child.lv_c.weight[dc],child.input_proj.weight[:,dc]])
 unit=unscaled(describe(parent),describe(child))
 child=Train(child,co);null=Train(parent,op)
 bank=d.bank(t)
 w=bank['candidate-warm']['x'];e=bank['candidate-eval']['x']
 assert len(w)==len(e)==512
 xt=w[:32].to(DEVICE)
 err=float((predict(child.m,xt)-predict(null.m,xt)).abs().max())
 assert err<1e-5,err
 pre=eval_loss(null.m,e,d.name,slot)
 vals=[];order=[]
 with warm_rate():
  for j in range(20):
   idx=np.random.default_rng(seed_for('same-warm',d.name,slot,j)).integers(0,512,64)
   order.extend(idx.tolist())
   x=w[idx].to(DEVICE)
   for branch in [null,child]:
    vals.append(branch.update(x,d.name,j,'warm-slot-'+str(slot)))
 values(torch.stack(vals))
 assert child.steps==null.steps==t+slot*20
 a=eval_loss(child.m,e,d.name,slot);b=eval_loss(null.m,e,d.name,slot)
 record=dict(t=t,slot=slot,new_width=1+dc,unit_cost=unit,cut=unit*P["scale"][d.fam],init=init,max_jump=err,warm_idx=digest(order),
     warm_rows=len(w),eval_rows=len(e),banks={k:dict(sha=digest(v['ids']),first=min(v['arrivals']),last=max(v['arrivals']))for k,v in bank.items()},
     child=a,pre=pre,local_null=b,net_before_penalty=min(b['J'],pre['J'])-a['J'],vs_null=b['J']-a['J'])
 return child,null,record

def cpuget(path):
 return torch.load(path,weights_only=True,map_location='cpu')
def unpack(pair):
 m=SOMA.unpack(pair['model']);return Train(m,Adam.unpack(m,pair['optimizer']))

ARMS=P['methods']; LEAVES=ARMS+['01','10','00']
def lock(seal=False):
 cfg=root/'configs/frozen.json'
 if seal:
  assert not cfg.exists()
  files=[*root.glob('core/**/*.py'),*root.glob('source/*.py'),*root.glob('source/*.json'),*root.glob('archive/*.json'),root/'core/reference/configs/run.json']
  files+=[root/x for x in ('pilot.py','policies.py','lag_policy.py','streams.py','run9.py','configs/plan.json','configs/threshold.json')]
  save(cfg,dict(files={str(k.relative_to(root)):sha(k)for k in sorted(files)},at=time.time()))
 content=read(cfg)
 for k,h in content['files'].items():assert sha(root/k)==h,k
 return sha(cfg)
def progress(d,a,t,msg=''):
 print(time.strftime('%H:%M:%S'),d.p.name,a,t,msg,flush=True)
def clock(a,t,rows,seed,k):
 return (delayed if a=='ema_guard20' else choose)(t,rows,seed,a,k)
def store_state(d,key,tr,obs,rows,edits,stamp):
 checkpoint(d.cache/(key+'.pt'),dict(stamp=stamp,state=pack_pair(*tr.snapshot()),obs=obs.pack(),rows=rows,edits=edits))
def restore(d,key,stamp):
 st=cpuget(d.cache/(key+'.pt'))
 assert st['stamp']==stamp
 ob=make_obs(d);ob.load(st['obs'])
 tr=unpack(st['state'])
 assert tr.steps==len(st['rows'])+20*len(st['edits'])
 return tr,ob,st['rows'],st['edits']
def prefix(d,stamp):
 fname=d.p/'base.json'
 if fname.exists():
  b=read(fname)
  assert stamp==b['lock'] and b['data']==clean(d.data)
  return b
 m,o=init(d)
 x=d.online(1)[0][:32]
 jump=float((predict(m,x)-predict(initialize(d.ds,d.seed),x)).abs().max())
 assert jump<1e-5
 sig=digest(m.pack())
 rows=[];obs=make_obs(d);tr=Train(m,o);req={}
 for t in range(1,1651):
  rows.append(step(d,tr,obs,t))
  if t%250==0:progress(d,'shared',t)
  if t<510 or t%10:continue
  for a in ARMS:
   if a not in req:
    row=clock(a,t,rows,d.seed,0)
    if row['request']:
     req[a]=row
     store_state(d,'pre_'+a,tr,obs,rows,[],stamp)
  if len(req)==len(ARMS):break
 assert len(req)==len(ARMS)
 b=dict(data=d.data,lock=stamp,init=sig,init_jump=jump,req=req,shared_steps=t,device=DEVICE)
 save(fname,b)
 progress(d,'shared',t,str({a:r['t'] for a,r in req.items()}))
 return b

def finish(d,a,b,stamp):
 f=d.p/(a+'.json');ck=d.cache/('resume_'+a+'.pt')
 if f.exists():
  z=read(f);assert z['lock']==stamp and z['sha']==sha(d.p/(a+'.pt'))
  return
 start=time.time()
 frozen=[r['t'] for r in read(d.p/'ema_R.json')['edits']]if a not in ARMS else []
 def act(tr,obs,rows,edits,req):
  slot=len(edits)+1;t=len(rows)
  child,hold,ev=duel(d,tr,t,slot)
  ev.update(reason=req['reason'],score=req['score'],grow=True)
  obs.clear_window()
  if a in ['ema_R','01']:
   key=('0'if slot==1 else ('10'if a=='ema_R' else '00'))
   store_state(d,'fork_'+key,hold,obs,rows,edits+[dict(ev,grow=False)],stamp)
  edits.append(ev)
  progress(d,a,t,ev['reason'])
  return child
 if ck.exists():
  tr,obs,rows,edits=restore(d,'resume_'+a,stamp)
 elif a in ARMS:
  tr,obs,rows,edits=restore(d,'pre_'+a,stamp)
  assert clock(a,len(rows),rows,d.seed,0)==b['req'][a]
  tr=act(tr,obs,rows,edits,b['req'][a])
 else:
  tr,obs,rows,edits=restore(d,'fork_'+('0'if a=='01'else a),stamp)
  assert [v['t'] for v in edits]==frozen[:len(edits)]
 for t in range(len(rows)+1,3001):
  rows.append(step(d,tr,obs,t))
  if len(edits)<2 and t%10==0:
   if a in ARMS:
    req=clock(a,t,rows,d.seed,len(edits))
   else:
    req=dict(request=t==frozen[1],reason='fixed_replay',score=None)
   if req['request']:tr=act(tr,obs,rows,edits,req)
  if t%250==0:progress(d,a,t,round(time.time()-start,2))
  if t%500==0 and t<3000:
   store_state(d,'resume_'+a,tr,obs,rows,edits,stamp)
 mask=''.join('1'if v['grow']else '0' for v in edits)
 assert mask==('11' if a in ARMS else a) and tr.steps==3040 and len(rows)==3000
 assert len(tr.m.cids)==d.w+mask.count('1')
 assert all(u['last']<=r['t'] for r in edits for u in r['banks'].values())
 model=SOMA.unpack(tr.m.pack()).pack()
 checkpoint(d.p/(a+'.pt'),model)
 save(f,dict(lock=stamp,family=d.fam,ds=d.ds,seed=d.seed,width=d.w,arm=a,device=DEVICE,rows=rows,
   edits=edits,init=b['init'],mask=mask,steps=tr.steps,order=digest([r['order']for r in rows]),
   model=digest(model),sha=sha(d.p/(a+'.pt'))))
 progress(d,a,'DONE',str([v['t']for v in edits]))
def select(records,mult):
 first=records['ema_R']['edits'][0]
 use=lambda ev:int(ev['net_before_penalty']>ev['cut']*mult)
 bit=use(first)
 second=records['ema_R' if bit else '01']['edits'][1]
 return str(bit)+str(use(second))
def group(d,stamp):
 b=prefix(d,stamp)
 for a in LEAVES:
  assert stamp==lock()
  finish(d,a,b,stamp)
  gc.collect()
  if DEVICE=='mps':torch.mps.empty_cache()
 z={a:read(d.p/(a+'.json')) for a in LEAVES}
 for k in ['order','init','lock']:assert len({v[k]for v in z.values()})==1
 for i in range(2):
  for key in ['init','warm_idx']:assert len({z[a]['edits'][i][key] for a in ARMS})==1
  for a in ['10','01','00']:
   for k in ['t','banks','warm_idx']:assert z['ema_R']['edits'][i][k]==z[a]['edits'][i][k]
 choices={str(v):select(z,v) for v in P['penalty_factors']}
 save(d.p/'trained.json',dict(lock=stamp,paths=choices,order=z['ema_R']['order'],
   sha={a:sha(d.p/(a+'.json'))for a in LEAVES},complete=time.time()))
 progress(d,'GROUP','DONE',str(choices))
if __name__=='__main__':
 if sys.argv[1]=='seal':print(lock(True))
 else:
  if DEVICE=='mps':assert torch.backends.mps.is_available()
  stamp=lock()
  for args in cases(sys.argv[1]):
   group(Stream(*args),stamp)
   gc.collect()
  print('FINISH',sys.argv[1])
