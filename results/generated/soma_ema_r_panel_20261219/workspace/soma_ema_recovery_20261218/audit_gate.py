"""Read only the original logs. Check every proposal against the actual P3 rule and online trigger, including reused histories."""
from assets import *
from math import log,ceil,isclose
from statistics import median,fmean
from collections import Counter
def main():
 cal=csvread(B/'configs/off_event.csv');n=len(cal);h=sorted(float(x['rise'])for x in cal)[ceil(.999*n)-1]
 assert n==3780 and abs(h-spec['policy']['H'])<1e-9
 lam=spec['policy']['lambda'];ledger=[];chains=[]
 for c in plan()['cases']:
  ds=c['dataset'];w=dict(controlled=128,cifar=4096,dsprites=8192,shapes3d=4096)[ds]
  for a in arms:
   old=c['arms'][a]
   p=PARENT/old['path']
   assert sha(p)==old['trajectory_sha256']
   q=read(p)
   cols=dict(dataset=ds,source=c['source'],seed=c['seed'],method=a)
   assert len(q['rows'])==3000 and len(q['edits'])==int(old['N'])
   alarms={};armed=True;avail=510;ignore=0
   if a=='ema_R':
    for t in range(510,2701,10):
     if ignore>=t:continue
     r=[fmean(i['R'] for i in q['rows'][j:j+10])for j in range(t-220,t,10)]
     m=median(r[:-2]);s=max(1e-6,1.4826*median(abs(i-m)for i in r[:-2]))
     rise=(min(r[-2:])-m)/s
     if rise<=h:armed=True
     elif armed and t>=avail:
      alarms[t+100]=rise;armed=False;avail=t+320;ignore=t+100
    assert list(alarms)==[e['t']for e in q['edits']]
   d=4
   for e in q['edits']:
    assert e['new_width']==d+1 and e['warm_rows']==e['eval_rows']==512
    gain=min(e['pre']['J'],e['local_null']['J'])-e['child']['J']
    u=(log((d+2)/(d+1))+(3*w+2)*.5*log(2048))/2048
    assert isclose(e['unit_cost'],u,abs_tol=1e-12,rel_tol=1e-13)and gain==e['net_before_penalty']
    kept=gain>lam*u
    assert kept==bool(e['grow'])
    ledger.append(dict(**cols,t=e['t'],confirm_step=e['t']-100 if a=='ema_R'else None,statistic=alarms.get(e['t']),d=d,h=w,pre=e['pre']['J'],null=e['local_null']['J'],grow=e['child']['J'],G=gain,U=u,P3=lam*u,prior_logged_cut=e['cut'],would_change_vs_zero=int(0<gain<=lam*u),accepted=int(kept)))
    d+=int(kept)
   assert d-4==int(old['accepted'])
   chains.append(dict(**cols,N=len(q['edits']),accepted=d-4,final=d+4,hash=old['model'],rows=len(q['rows']),init=q['init'],data_order=q['order']))
  assert all(len({v[k]for v in chains[-3:]})==1 for k in ['N','init','data_order'])
 write_csv(ROOT/'evidence/gate_ledger.csv',ledger)
 write_csv(ROOT/'evidence/training.csv',chains)
 info=dict(total=len(ledger),cut0=sum(r['prior_logged_cut']==0 for r in ledger),mismatch=sum(not isclose(r['P3'],r['prior_logged_cut'],abs_tol=1e-12)for r in ledger),flips=sum(r['would_change_vs_zero']for r in ledger),keeps=sum(r['accepted']for r in ledger),method={})
 for a in arms:
  rs=[r for r in ledger if r['method']==a]
  info['method'][a]=dict(n=len(rs),kept=sum(r['accepted']for r in rs),flips=sum(r['would_change_vs_zero']for r in rs))
 print(info);save(ROOT/'evidence/gate.json',info)
if __name__=='__main__':main()

