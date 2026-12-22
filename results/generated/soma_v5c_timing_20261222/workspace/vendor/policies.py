"""Three paired opportunities strategies. t & EMA-R are the ONLY online inputs."""
import random,statistics,json
from pathlib import Path
H=json.loads((Path(__file__).parent/"configs/threshold.json").read_text())["H"]
SLOTS=((510,1650),(1660,2800))   # 2 equally long intervals, incl endpoints
POLICIES=('ema_R','periodic','random')
def target(seed,k,method):
 lo,hi=SLOTS[k]
 if method=='periodic':return (lo+hi)//2
 if method=='random':return random.Random(f'soma-fixed-budget-v1/{seed}/{k}').randrange(lo,hi+1,10)
 if method=='ema_R':return None
 raise ValueError(method)
def detect(trace):
 # The two full blocks must both exceed a threshold using strictly earlier data.
 assert len(trace)>=220 and len(trace)%10==0
 x=[row['R'] for row in trace[-220:]]
 v=[statistics.fmean(x[i:i+10]) for i in range(0,220,10)]
 med=statistics.median(v[:-2])
 mad=max(1.e-6,1.4826*statistics.median(abs(z-med)for z in v[:-2]))
 score=(min(v[-2:])-med)/mad
 return dict(score=score,median=med,scale=mad,first=v[-2],last=v[-1],exceeds=score>H)
def choose(t,trace,seed,method,used):
 assert len(trace)==t and t%10==0 and method in POLICIES
 stat=detect(trace);result=dict(t=t,**stat,request=False,reason='',slot=None)
 if used>=len(SLOTS):return result
 lo,hi=SLOTS[used]
 if t<lo:return result
 if t>hi:raise ValueError('Expired compulsory budget slot')
 result['slot']=used+1
 if method=='ema_R':
  if stat['exceeds']:result.update(request=True,reason='rise')
  elif t==hi:result.update(request=True,reason='deadline')
 elif t==target(seed,used,method):
  result.update(request=True,reason=method)
 return result
def net_choice(gain,cut,order):
 """Loss benefit and complexity cost use the same units. Zero net benefit abstains."""
 net={k:gain[k]-cut[k]for k in order}
 best=max(order,key=net.get)
 return (best if net[best]>0 else 'none'),net

