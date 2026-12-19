"""Diagnostics locked to the selected b0/up100 setting. No reselection."""
from audit_selected import *
def extra():
 rr=list(csv.DictReader((R/'trajectories.csv').open(encoding='utf-8-sig')))
 events=list(csv.DictReader((R/'events.csv').open(encoding='utf-8-sig')))
 full=[];brief=[];tasks=[]
 for s in ['dev','check']:
  for ds in dslist:
   sub=[r for r in rr if r['split']==s and r['dataset']==ds]
   for mode in ['natural','fixed']:
    arms={a:[r for r in sub if r['mode']==mode and r['arm']==a]for a in policies}
    names=[k for k,v in arms['ema_R'][0].items()if k.startswith(('S1_','S2_','S3_'))and v!='']
    for k in names:
     vals={a:fmean(float(q[k])for q in arms[a])for a in policies}
     tasks.append(dict(split=s,dataset=ds,mode=mode,task=k,**vals,delta_periodic=vals['ema_R']-vals['periodic'],delta_random=vals['ema_R']-vals['random']))
   b=[r for r in sub if r['arm']=='ema_R' and r['mode']=='fixed']
   nt=[r for r in sub if r['arm']=='ema_R' and r['mode']=='natural']
   data=[]
   for r in b:
    x=next(q for q in nt if r['family']==q['family']and r['seed']==q['seed'])
    same=r['times']==x['times']
    u=load(D/r['path']);v=load(D/x['path'])
    assert u['init']==v['init'] and u['order']==v['order']
    bp=Path(r['path']);np=Path(x['path'])
    assert load(D/bp.parent/('probe_'+bp.name))['probe_hash']==load(D/np.parent/('probe_'+np.name))['probe_hash']
    if same and x['accepted']=='2':
     assert abs(float(r['BA'])-float(x['BA']))<1e-6,(r,x)
    data.append(dict(dataset=ds,split=s,family=r['family'],seed=int(x['seed']),fixed_times=r['times'],natural_times=x['times'],same=same,
       accepted=int(x['accepted']),fixed_BA=float(r['BA']),natural_BA=float(x['BA']),difference=float(r['BA'])-float(x['BA'])))
   full+=data
   changed=[v for v in data if v['same'] and v['accepted']<2]
   e=[x for x in events if x['dataset']==ds and x['arm']=='ema_R' and x['mode']=='natural' and x['split']==s]
   reasons=Counter('pre'if float(x['Jpre'])<float(x['Jnull']) else 'null'for x in e if x['accepted']=='0')
   brief.append(dict(dataset=ds,split=s,total=len(data),same=sum(x['same']for x in data),forced_adv=fmean(x['difference']for x in data),
     matched_gate_differences=len(changed),subset_adv=fmean(x['difference']for x in changed)if changed else None,positive=sum(x['difference']>0 for x in changed),
     rejected_on_pre=reasons['pre'],rejected_on_null=reasons['null']))
 table('timing_details',full);table('timing_summary',brief);table('task_results',tasks)
 for r in brief:
  if r['split']=='check':print(r)
if __name__=='__main__':extra()

