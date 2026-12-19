"""Independent, stdlib-only check. Only the locked rule is shown in the selected report."""
from pathlib import Path
import csv,json,sys,hashlib,math,random,statistics
from collections import Counter
from statistics import fmean
from policies import H,detect,target
D=Path(__file__).resolve().parent
R=D/'reports'
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2))
def table(name,items):
 with (R/(name+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in items for k in r)))
  w.writeheader();w.writerows(items)
p=load(D/'configs/plan.json')
frozen=D/'configs/frozen.json';choice=load(D/'results/choice.json');registered=load(D/'core/registry.json')
dslist={'controlled':['product_fourier','mixed_harmonics'],'cifar':['cifar'],'dsprites':['dsprites'],'shapes3d':['shapes3d']}
policies=['ema_R','periodic','random']
def digest_seed(*a):return int.from_bytes(hashlib.sha256(json.dumps(a,separators=(',',':')).encode()).digest()[:8],'little')%(2**63-1)
def sched(n,arm,s,f):
 if n==0:return []
 if arm=='periodic':
  step=max(32,220//n);q=[(220-step*(n-1))//2+i*step for i in range(n)]
 else:
  rng=random.Random(digest_seed('matched-natural-R-v1',f,s,'time'))
  q=[a+j*31 for j,a in enumerate(sorted(rng.sample(range(220-31*(n-1)),n)))]
 return [610+10*v for v in q]
def clock_natural(r):
 earliest=510;armed=True;a=[]
 for t in range(510,2701,10):
  if a and t<=a[-1][0]:continue
  hit=detect(r[:t])['exceeds']
  if not hit:armed=True
  elif armed and t>=earliest:
   a.append((t+100,t));earliest=t+320;armed=False
 return a
def clock_fixed(r):
 a=[]
 for j in [510,1660]:
  u=next((t for t in range(j,j+1041,10)if detect(r[:t])['exceeds']),None)
  a.append((u+100 if u else j+1140,u))
 return a
def check_headers():
 assert sha(frozen)==choice['seal']==registered['plan']
 for k,h in load(frozen)['files'].items():assert sha(D/k)==h,k
 assert choice['screen']==sha(D/'results/screen.json')
 assert sha(D/'natural/paired.py')==registered['runner']and sha(D/'results/choice.json')==registered['chosen']
 assert choice['pack']=='b0' and choice['rule']=='up100'
 assert set(p['seeds']).isdisjoint(p['confirm']) and len(set(p['confirm']))==12
 assert p['packs']['b0']==dict(dc=4,kl=.01,lr=.001)
 assert p['rules']['up100']==dict(side='up',wait=100) and choice['n_screened']==16
 cfg=load(D/'core/reference/configs/run.json')
 assert cfg['model']['sigma']==.1 and cfg['model']['beta_kl']==.01 and cfg['datasets']['dsprites']['likelihood']=='gaussian'
 screen=load(D/'results/screen.json')
 assert [x['dataset']for x in screen]==list(dslist)
 ok=set(p['rules'])
 for q in screen:
  assert set(q['margins'])==ok
  ref=load(D/'results/dev/b0'/q['dataset']/'metrics.json')['data']
  for key,val in q['margins'].items():
   assert abs(ref[key]['BA']-max(ref[a]['BA']for a in policies[1:])-val)<1e-10
  ok={k for k,v in q['margins'].items()if v>0}
 assert ok=={'up100'}
def verify_one(mode,stage,ds,f,seed,full):
 natural=mode=='natural';edges=p['layouts'][str(seed)]
 path=(D/'core/results'/stage/f'{f}_{seed}_d4')if natural else (D/'results'/stage/'b0'/ds/f'{f}_{seed}')
 stamp=sha(D/'core/registry.json'if natural else frozen)
 if natural:
  meta=load(path/'complete.json');n=load(path/'count.json')['N']
  assert meta['n']==n and meta['stamp']==stamp and meta['edges']==edges
 else:
  meta=load(path/'done.json');trained=load(path/'trained.json');n=2
  assert sha(path/'trained.json')==meta['trained']and trained['edges']==edges and meta['lock']==stamp
 assert (meta if natural else trained)['split']['fam']==f
 if ds!='controlled':assert (meta if natural else trained)['split']['split']['roles']['physical_identity_cross_role_overlap']==0
 rows=[];initial=None;models=set();first=None;paths=set();events=[]
 for arm in policies:
  if not natural:
   key='up100'if arm=='ema_R'else arm
   a=meta['arms'][key];tag=a['tag']
  else:tag=arm
  raw=path/(tag+'.json');probe=path/('probe_'+tag+'.json');pt=path/(tag+'.pt')
  z=load(raw);q=load(probe);r=z['rows'];ee=z['edits']
  if full:assert sha(pt)==z['sha']
  paths.add(str(pt.relative_to(D)))
  assert q['raw_sha']==sha(raw)and z['model']==q['model']and z['order']==meta['order']
  assert q['scorer']==sha(D/'assess.py') and q['probe_hash']==meta['probe_hash']
  assert q['lock']==z['lock']==stamp
  assert abs(q['BA']-fmean(q['tasks'].values()))<1e-9 and len(q['tasks'])=={'controlled':6,'cifar':3,'dsprites':6,'shapes3d':7}[ds]
  assert all(sum(u['support'])==512 and min(u['support'])>=1 for u in q['raw_tasks'].values())
  assert z['steps']==3000+20*n and len(r)==3000 and n==len(ee)
  assert z['width']==4 and z['seed']==seed and z['family']==f
  assert all(v['t']==i+1 and (v['R'] is None)==(i<20) and math.isfinite(v['loss']) and math.isfinite(v['mse'])for i,v in enumerate(r))
  if initial is None:initial=z['init'];first=z
  assert initial==z['init']
  cut=min(ee[0]['t'],first['edits'][0]['t'])if n else 3000
  assert max(abs(x['mse']-y['mse'])for x,y in zip(r[:cut],first['rows'][:cut]))<1e-5
  models.add(z['model'])
  if natural:
   assert meta['probes'][arm]==sha(probe)
   if arm=='ema_R':assert clock_natural(r)==[(e['t'],e['alarm'])for e in ee]
   else:assert [e['t']for e in ee]==z['schedule']==sched(n,arm,seed,f)
   assert all(e['grow']==(e['net_before_penalty']>0) for e in ee)
   assert not any(y['t']-x['t']<320 for x,y in zip(ee,ee[1:]))
   assert all(610<=e['t']<=2800 and e['t']%10==0 for e in ee)
   assert z['ledger']['all_extra_updates']==n*40 and z['ledger']['deployed_extra']==n*20
   seconds=z['ledger']['edit_seconds']
   fallback=0
  else:
   assert sha(probe)==a['probe']and a['BA']==q['BA']and a['raw']==sha(raw)
   assert [e['t']for e in ee]==[v['t']for v in a['requests']]
   if arm=='ema_R':assert clock_fixed(r)==[(e['t'],e['signal_at'])for e in a['requests']]
   else:assert [e['t']for e in ee]==[target(seed,j,arm)for j in range(2)]
   assert all(e['grow']for e in ee)
   seconds=None;fallback=sum(e['reason']=='deadline'for e in a['requests'])
  count=sum(e['grow']for e in ee)
  if natural:assert z['final_dim']==8+count
  assert all(y['dc']==4+sum(e['grow'] and y['t']>e['t']for e in ee)for y in r)
  label=dict(mode=mode,split=stage,dataset=ds,family=f,seed=seed,arm=arm)
  for j,e in enumerate(ee):
   assert e['cut']==0 and e['max_jump']<1.e-5 and e['warm_idx']==first['edits'][j]['warm_idx']
   assert e['warm_rows']==e['eval_rows']==512 and all(b['last']<=e['t']for b in e['banks'].values())
   assert e['net_before_penalty']==min(e['pre']['J'],e['local_null']['J'])-e['child']['J']
   reason=('rise'if arm=='ema_R'else arm)if natural else a['requests'][j]['reason']
   events.append(dict(**label,index=j+1,t=e['t'],reason=reason,signal=e.get('alarm')if natural else a['requests'][j]['signal_at'],
    gain=e['net_before_penalty'],accepted=int(e['grow']),Jpre=e['pre']['J'],Jnull=e['local_null']['J'],Jgrow=e['child']['J'],seconds=e.get('edit_seconds')))
  rows.append(dict(**label,requests=n,accepted=count,deadlines=fallback,dim=8+count,all_extra=40*n,kept_extra=20*n,
   update_examples=2560*n,eval_examples=1536*n,jump_examples=64*n,seconds=seconds,BA=q['BA'],MSE=q['mse'],
   times=' '.join(str(e['t'])for e in ee),path=str(raw.relative_to(D)),digest=z['model'],**q['tasks']))
 if not n:assert len(models)==1
 return rows,events,paths
def sign(x):
 w=sum(i>0 for i in x);l=sum(i<0 for i in x);n=w+l
 value=sum(math.comb(n,k)for k in range(w,n+1))/2**n
 return dict(delta=fmean(x),win=w,loss=l,tie=len(x)-n,p=value if len(x)==12 else None)
def aggregate(rr):
 sm=[];pairs=[];tests=[]
 for mode in ('fixed','natural'):
  for stage,seeds in [('dev',p['seeds']),('check',p['confirm'])]:
   for ds,fs in dslist.items():
    k=dict(mode=mode,split=stage,dataset=ds)
    sub=[r for r in rr if all(r[a]==b for a,b in k.items())]
    assert len(sub)==3*len(fs)*len(seeds)
    byseed=[]
    for sd in seeds:
     row=dict(**k,seed=sd)
     for arm in policies:
      v=[r['BA']for r in sub if r['seed']==sd and r['arm']==arm]
      assert len(v)==len(fs)
      row[arm]=fmean(v)
     byseed.append(row);pairs.append(row)
    for arm in policies:
     v=[r for r in sub if r['arm']==arm]
     z=dict(**k,arm=arm,n=len(seeds),traj=len(v),BA=fmean(r[arm]for r in byseed),MSE=fmean(r['MSE']for r in v),dim=fmean(r['dim']for r in v),minimum_dim=min(r['dim']for r in v),maximum_dim=max(r['dim']for r in v),
        zero=sum(r['requests']==0 for r in v),seconds=sum(r['seconds']for r in v)if mode=='natural'else None)
     z.update({key:sum(r[key]for r in v)for key in ['requests','accepted','deadlines','all_extra','kept_extra','update_examples','eval_examples','jump_examples']})
     sm.append(z)
    for a in policies[1:]:
     diffs=[r['ema_R']-r[a]for r in byseed]
     tests.append(dict(**k,peer=a,**sign(diffs)))
 return sm,pairs,tests
def audit(full=True):
 check_headers();rr=[];ev=[];paths=set()
 for mode in ('fixed','natural'):
  for stage,seeds in [('dev',p['seeds']),('check',p['confirm'])]:
   for ds,fs in dslist.items():
    for seed in seeds:
     for f in fs:
      runs,events,used=verify_one(mode,stage,ds,f,seed,full)
      rr.extend(runs);ev.extend(events);paths.update(used)
   print(mode,stage,len(rr),flush=True)
 assert len(rr)==450
 sm,pairs,tests=aggregate(rr)
 flags={}
 for mode in ('fixed','natural'):
  for stage in ('dev','check'):
   v=[t for t in tests if t['mode']==mode and t['split']==stage]
   assert len(v)==8
   flags[mode+'_'+stage]=dict(all_positive=all(t['delta']>0 for t in v),smallest=min(t['delta']for t in v),
     stable=all(t['delta']>0 and t['p']<=.00625 for t in v)if mode=='fixed'and stage=='check'else None)
 assert flags['fixed_dev']['all_positive'] and abs(flags['fixed_dev']['smallest']-choice['smallest'])<1e-8
 for key,items in [('trajectories',rr),('events',ev),('summary',sm),('paired',pairs),('comparisons',tests)]:table(key,items)
 payload=dict(flags=flags,summary=sm,comparisons=tests,pairs=pairs)
 dump(R/'selected.json',payload)
 details=dict(rows=len(rr),natural_pairs=75,fixed_pairs=75,verified_paths=len(paths)if full else None,lock=sha(frozen),choice=sha(D/'results/choice.json'),natural=sha(D/'core/registry.json'))
 if full:dump(R/'verification.json',details)
 print(details,flags)
 return payload
if __name__=='__main__':audit('--lite' not in sys.argv)

