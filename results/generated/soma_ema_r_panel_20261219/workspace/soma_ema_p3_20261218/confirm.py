"""Fresh, single locked candidate replication. No tuning on these outcomes."""
from screen import *
from concurrent.futures import ThreadPoolExecutor
import subprocess
REG=WORK/'protocol'
RUN=WORK/'replicate'
LOCK=REG/'replication_lock.json'
def getlock():
 w=REG/'winner.json'
 assert w.exists()and load(w)==seal_choice()
 p=load(w)
 if p['selected'] is None:raise RuntimeError('NO WINNER')
 return dict(sign=signature(),winner=sha(w),program=sha(Path(__file__)),selection=sha(WORK/'screen.py'),decision=sha(REG/'confirmation.json'),
     s=PLAN['holdout'],layouts={str(s):e.layout(s)for s in PLAN['holdout']},rule=p['selected']['rule'],tier=p['selected']['tier'])
def prepare():
 e.check_headers()
 lock=getlock()
 assert len(set(lock['s']))==12 and not set(lock['s'])&(set(PLAN['dev'])|set(load(BASE/'configs/plan.json')['confirm']))
 if LOCK.exists():assert lock==load(LOCK)
 else:write(LOCK,lock)
 return lock
def unit(f,s,lock):
 assert s in lock['s']
 e.OUT=RUN
 x=Experiment(f,s)
 p=x.now/'sealed.json'
 if p.exists():
  assert load(p)['lock']==sha(LOCK);return
 r=lock['rule'];t=lock['tier']
 run(x,r,t)
 v=load(x.now/(r+'_'+t+'.json'))
 assert v['coefficient']==TIERS[t] and v['stamp']==signature()
 assert len({a['init']for a in v['arms'].values()})==1 and len({a['order']for a in v['arms'].values()})==1
 write(p,dict(**v,lock=sha(LOCK)))
 note('sealed',f,s)
def sign(delta):
 k=sum(x>0 for x in delta);m=sum(x<0 for x in delta);n=k+m
 tail=sum(math.comb(n,v)for v in range(k,n+1))/(2**n)
 return dict(w=k,l=m,t=len(delta)-n,p=tail,avg=fmean(delta),passes=tail<=.05/8 and fmean(delta)>0)
def results(ds,lock):
 vals={}
 for f in families(ds):
  for s in lock['s']:
   p=RUN/f'{f}_{s}'/'sealed.json';q=load(p)
   assert q['lock']==sha(LOCK) and q['seed']==s and q['family']==f
   vals[f,s]=q['arms']
 x=summarize(vals,TIERS[lock['tier']],ds,lock['s'])
 checks={a:sign([x['scores']['ema_R']['ys'][k]-x['scores'][a]['ys'][k] for k in range(len(lock['s']))])for a in NETS[1:]}
 return dict(result=x,tests=checks,passed=all(c['passes']for c in checks.values()))
def run_next(dataset):
 lock=prepare()
 for ds in DOM[:DOM.index(dataset)]:assert results(ds,lock)['passed']
 if dataset=='controlled':
  def wk(pair):
   f,s=pair
   with (WORK/'logs'/f'new_{f}.log').open('a')as log:
    subprocess.run([sys.executable,'-B','-u','confirm.py','unit',f,str(s)],env=dict(os.environ,SOMA_DEVICE='cpu',KMP_USE_SHM='0'),cwd=WORK,check=True,stdout=log,stderr=log)
  with ThreadPoolExecutor(max_workers=3)as pool:list(pool.map(wk,[(f,s)for s in lock['s']for f in families(dataset)]))
 else:
  for s in lock['s']:
   unit(dataset,s,lock)
   gc.collect()
   if hasattr(e,'torch'):e.torch.mps.empty_cache()
 report=results(dataset,lock)
 write(RUN/(dataset+'.json'),report)
 note(dataset,report['tests'])
 return report['passed']
if __name__=='__main__':
 if sys.argv[1]=='unit':unit(sys.argv[2],int(sys.argv[3]),prepare())
 else:
  for dataset in DOM:
   fp=RUN/(dataset+'.json')
   if fp.exists():
    assert load(fp)==results(dataset,prepare())
    ok=load(fp)['passed']
   else:ok=run_next(dataset)
   if not ok:
    write(RUN/'conclusion.json',dict(lock=sha(LOCK),pass_all=False,stop=dataset,completed=DOM[:DOM.index(dataset)+1]))
    note('STOP',dataset,'joint success impossible')
    break
  else:write(RUN/'conclusion.json',dict(lock=sha(LOCK),pass_all=True,completed=DOM))
