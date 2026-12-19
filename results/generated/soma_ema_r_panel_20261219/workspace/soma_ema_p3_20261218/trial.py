import engine as e
from engine import NETS,OUT,PLAN,load,write,signature,group,Experiment,check_headers
from pathlib import Path
import sys,os,gc
def run(ex,rule,tier):
 mode='both'if rule.startswith('both')else'up';wait=int(rule[len(mode):])
 lam=next(v['lambda']for v in PLAN['tiers']if v['id']==tier)
 out=ex.now/(rule+'_'+tier+'.json')
 pk=group(ex,mode,wait,lam)
 result=dict(stamp=signature(),family=ex.f,seed=ex.s,mode=mode,delay=wait,coefficient=lam,arms=pk)
 if out.exists():assert result==load(out)
 else:write(out,result)
 print('ready',ex.f,ex.s,rule,tier,[(len(pk[k]['events']),sum(v['keep']for v in pk[k]['events']),round(pk[k]['BA'],4)) for k in NETS],flush=True)
if __name__=='__main__':
 check_headers()
 for f in sys.argv[2:]:
  for s in PLAN['dev']:
   x=Experiment(f,s)
   for key in sys.argv[1].split(','):run(x,*key.split(':'))
   del x;gc.collect()
   if hasattr(e,'torch')and e.design.DEVICE=='mps':e.torch.mps.empty_cache()
