"""Separate diagnostic on the 12 previously used seeds. Never visible to selection."""
import engine as e
from engine import BASE,WORK,NETS,load,PLAN,group,write,signature,Experiment,check_headers,ratio,sha,decisions,sched,note
import csv,sys,gc
ROOT=WORK/'archive12'
OLDER=BASE/'core/results/check'
OLDSEEDS=load(BASE/'configs/plan.json')['confirm']
L=next(x['lambda'] for x in PLAN['tiers']if x['id']=='one_stage')
class Prior(Experiment):
 def setup(self):
  if 'Stream' not in e.__dict__:e.prep()
  e.st.P['layouts'][str(self.s)]=load(BASE/'configs/plan.json')['layouts'][str(self.s)]
  return super().setup()
 def new(self,*args):
  if self.audit_only:raise LookupError('decision changed')
  return super().new(*args)
def one(f,s,audit_only):
 e.OUT=ROOT
 ex=Prior(f,s);ex.audit_only=audit_only
 path=ex.now/'p3.json'
 if path.exists():
  assert load(path)['stamp']==signature()
  return True
 ex.old=OLDER/f'{f}_{s}_d4'
 ex.meta=load(ex.old/'complete.json')
 assert ex.meta['stamp']==sha(BASE/'core/registry.json')
 for a in NETS:ex.add(ex.old/(a+'.json'),True)
 try: pack=group(ex,'up',100,L)
 except LookupError:return False
 write(path,dict(stamp=signature(),seed=s,family=f,mode='up',delay=100,coefficient=L,arms=pack))
 return True
if __name__=='__main__':
 check_headers()
 for f in sys.argv[2:]:
  for s in OLDSEEDS:
   ok=one(f,s,sys.argv[1]=='audit')
   note(f,s,'scored' if ok else 'new branch needed')
   gc.collect()
   if hasattr(e,'torch')and e.design.DEVICE=='mps':e.torch.mps.empty_cache()
