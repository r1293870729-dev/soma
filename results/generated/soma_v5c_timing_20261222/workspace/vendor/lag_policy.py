"""Exploratory protected timing. No true boundaries, gradients gate only using past checks."""
from policies import SLOTS,detect
from statistics import fmean
METHOD='ema_guard20'
def gradient(trace,when):
 return fmean(trace[j-1]['rms']for j in range(when-40,when+1,10))
def delayed(t,trace,seed,method,used):
 assert t==len(trace) and method==METHOD and t%10==0
 stat=detect(trace);check=dict(t=t,**stat,request=False,reason='',slot=None)
 if used==2:return check
 lo,hi=SLOTS[used]
 if t<lo:return check
 assert t<=hi
 check['slot']=used+1
 if t-20>=lo:
  q=t-20;v=detect(trace[:q])
  g0=gradient(trace,q);g1=gradient(trace,t)
  check.update(confirmed_at=q,confirmed_score=v['score'],g5_at_detection=g0,g5_at_edit=g1)
  if v['exceeds']and g0<100 and g1<100:
   check.update(request=True,reason='rise_wait20')
 if t==hi and not check['request']:check.update(request=True,reason='deadline')
 return check
