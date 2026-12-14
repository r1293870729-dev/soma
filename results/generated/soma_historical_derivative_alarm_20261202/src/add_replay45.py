"""Extend original derivative viewer with a separately summarized exact45 cohort."""
import csv,json,time,hashlib,collections
from pathlib import Path
import numpy as np
import analyze as A
import summarize as G
ROOT=Path(__file__).resolve().parents[1];NATIVE=ROOT.parent/'soma_native_ema_value_validation_20261202';SOURCE=Path(json.loads((NATIVE/'configs/plan.json').read_text())['source_project'])/'results/generated/fresh_001'
P=json.loads((ROOT/'configs/replay45_plan.json').read_text());OUT=ROOT/'data/replay45';OUT.mkdir(exist_ok=True);PINS={};COUNTS=collections.Counter()
LABELS={'xi':'单stage Ξ（不读阶段编号）','xi_stage':'stage-keyed Ξ（有阶段权限）','pixel_mse':'像素MSE','reconstruction':'训练重构项','kl':'KL','objective':'VAE总目标：重构＋0.0001KL','lambda_max':'最大特征值 · 单stage','spike_rank':'超边缘尖峰数 · 单stage','white_trace':'白化协方差迹 · 单stage','ema_trace':'EMA参考迹 · 单stage'}
def pin(p):p=Path(p);PINS[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return p
def read(p):
 with pin(p).open() as f:return list(csv.DictReader(f))
def save(p,x):A.save(p,x)
def load_raw(u,role,prefix_native,prefix_train):
 nr=prefix_native+[x for x in read(NATIVE/'results/replay_001'/u/role/'native_every_batch.csv') if int(x['step'])<=3000]
 tr=prefix_train+[x for x in read(SOURCE/u/role/'trajectory.csv') if int(x['step'])<=3000]
 assert len(nr)==len(tr)==3000
 for t,(x,y) in enumerate(zip(nr,tr),1):
  assert int(x['step'])==int(y['step'])==t and x['pre_model_sha256']==y['model_sha256'];COUNTS['same_parent_pre_prediction_state']+=1
 fields={'xi':('blind_xi','blind_eligible'),'xi_stage':('native_xi','native_eligible'),'lambda_max':('blind_lambda_max','blind_eligible'),'spike_rank':('blind_spikes','blind_eligible'),'white_trace':('blind_white_trace','blind_eligible'),'ema_trace':('blind_baseline_trace','blind_eligible')}
 out={k:np.array([float(x[field]) if x[eligible]=='True' and x[field] not in ['',None] else np.nan for x in nr]) for k,(field,eligible) in fields.items()}
 for k in ['pixel_mse','reconstruction','kl','objective']:out[k]=np.array([float(x[k]) for x in tr])
 return out
def main():
 start=time.monotonic();specs=json.loads(pin(NATIVE/'data/single_stage_manifest.json').read_text())['units'];events=[];flows=[];fits=[];units=[]
 for i,spec in enumerate(specs):
  u=spec['name'];name='replay45__'+u;spec=dict(**{k:v for k,v in spec.items() if k!='name'},name=name,source_name=u,cohort='replay45')
  pn=read(NATIVE/'results/replay_001'/u/'burnin/native_every_batch.csv');pt=read(SOURCE/u/'burnin/trajectory.csv');assert len(pn)==len(pt)==500
  raw=load_raw(u,'hval-changing',pn,pt);stable=load_raw(u,'stable-alarm-coverage',pn,pt);prior=json.loads(pin(NATIVE/'data'/f'probe__{u}.json').read_text());probes={};probe_methods={}
  for role,key in [('hval-changing','probe_fixed_s1_mu'),('stable-alarm-coverage','probe_stable_fixed_s1_mu')]:
   arr=np.full(3000,np.nan);rr=prior['branches'][role]['probe']
   for row in rr:
    t=int(row['step'])
    if t<=3000:arr[t-1]=float(row['balanced_accuracy'])
   probes[key]=arr;probe_methods[key]=dict(label=('稳定流：' if 'stable' in key else '变化流：')+'固定S1 μ探针 BA · '+prior['primary_task'],timing='pre-update',color='#2473a6' if 'stable' not in key else '#16865e')
  b=dict(spec=spec,methods={k:dict(label=LABELS[k]) for k in P['metrics']},raw=raw,stable_raw=stable,stable_meta=dict(first_ready=1001,eligible_after1000=int(np.isfinite(stable['xi'][1000:]).sum()),source_role='stable-alarm-coverage',controlled_available=True),probe_methods=probe_methods,probes=probes,models={},alarms={},stable_alarms={},primary_task=prior['primary_task'],probe_classes=int(rr[0]['classes']))
  for mid in P['metrics']:
   a=raw[mid];center=float(np.nanmedian(a[500:1000]))
   for tf in P['transforms']:
    ident=mid+'::'+tf;score=A.transform(a,tf,center);normal=A.transform(stable[mid],tf,center);cal=score[500:1000];values=cal[np.isfinite(cal)];th,counts,n=A.catalogue(cal);model=dict(metric=mid,transform=tf,center=center,cal_mean=float(values.mean()) if n else None,cal_std=float(values.std()) if n else None,cal_median=float(np.median(values)) if n else None,cal_values_sorted=np.sort(values),fits={})
    for budget in [5,10,20]:
     ft=A.fit(th,counts,n,budget);model['fits'][str(budget)]=ft;fits.append(dict(**spec,metric=mid,transform=tf,budget=budget,**ft));flags=A.alarm(score,ft['threshold']);sf=A.alarm(normal,ft['threshold']);b['alarms'][ident+'::'+str(budget)]=(np.flatnonzero(flags)+1).tolist();b['stable_alarms'][ident+'::'+str(budget)]=(np.flatnonzero(sf)+1).tolist();sn=int(np.isfinite(normal[1000:]).sum());nb=int(sf[1000:].sum())
     for H in [10,30,100]:
      ee,ff=A.evaluate(score,flags,H)
      for e in ee:events.append(dict(**spec,metric=mid,transform=tf,budget=budget,H=H,calibration_status=ft['status'],**e))
      flows.append(dict(**spec,metric=mid,transform=tf,budget=budget,H=H,calibration_status=ft['status'],calibration_rate=ft['achieved'],stable_alarms=nb,stable_opportunities=sn,stable_FAR=1000*nb/sn if sn else None,**ff))
    b['models'][ident]=model
  save(OUT/f'{name}.json',b);(OUT/f'{name}.js').write_text('window.registerDerivative('+json.dumps(name)+','+json.dumps(A.clean(b),ensure_ascii=False,separators=(',',':'),allow_nan=False)+');\n');units.append(spec);print('replay45 derivative',i+1,'/45',u,flush=True)
 for filename,rr in [('replay45_event_results.csv',events),('replay45_flow_results.csv',flows),('replay45_calibration.csv',fits)]:A.export_csv(ROOT/'reports'/filename,rr)
 manifest=dict(units=units,plan=P,replay45=True,data_dir='replay45/',cohort_label='最新45条完整重放 · 单stage导数分析',default_unit='replay45__product_fourier_z4_seed201',labels=LABELS)
 save(ROOT/'data/replay45_manifest.json',manifest);(ROOT/'data/replay45_manifest.js').write_text('window.REPLAY45_DERIVATIVE_MANIFEST='+json.dumps(A.clean(manifest),ensure_ascii=False,separators=(',',':'))+';\n')
 summarize(units)
 for path,h in PINS.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h,path
 save(ROOT/'provenance/replay45_input_pins.json',PINS);save(ROOT/'reports/replay45_analysis_check.json',dict(status='complete',parents=45,switch_events=90,stable_controls=45,metrics=P['metrics'],transforms=P['transforms'],new_training_updates=0,new_direct_switch_alarm_analysis=True,old_supervised_risk_alarms_unchanged=True,calibration=[501,1000],calibration_role='changing-S1-prefix',cooldown_training_steps=30,checks=COUNTS,source_files_unchanged=len(PINS),elapsed_seconds=time.monotonic()-start))
def summarize(units):
 def read_csv(name):
  with (ROOT/'reports'/name).open() as f:return list(csv.DictReader(f))
 events=read_csv('replay45_event_results.csv');flows=read_csv('replay45_flow_results.csv');fits=read_csv('replay45_calibration.csv');G.GE.clear();G.GF.clear()
 for r in events:G.GE[r['metric'],r['transform'],r['budget'],r['H']].append(r)
 for r in flows:G.GF[r['metric'],r['transform'],r['budget'],r['H']].append(r)
 names={s['name'] for s in units};scopes=['all','images','controlled','dsprites','shapes3d','cifar'];scope_units={scope:(names if scope=='all' else {s['name'] for s in units if (s['dataset']!='controlled' if scope=='images' else s['dataset']==scope)}) for scope in scopes};out=[];pairs=[]
 for mid in P['metrics']:
  for tf in P['transforms']:
   for budget in [5,10,20]:
    common={r['name'] for r in fits if r['metric']=='xi' and r['transform']==tf and int(r['budget'])==budget and r['status']=='target'}&{r['name'] for r in fits if r['metric']==mid and r['transform']==tf and int(r['budget'])==budget and r['status']=='target'}
    for H in [10,30,100]:
     for scope in scopes:
      subset=scope_units[scope];out.append(G.summarize(events,flows,subset,mid,tf,budget,H,scope))
      if mid!='xi':
       same=common&subset;pairs.append(dict(candidate=mid,transform=tf,budget=budget,H=H,scope=scope,common_calibration_parents=len(same),units=sorted(same),xi=G.summarize(events,flows,same,'xi',tf,budget,H,scope),candidate_result=G.summarize(events,flows,same,mid,tf,budget,H,scope)))
 look={(r['name'],r['switch'],r['transform']):r for r in events if r['metric']=='xi' and r['budget']=='10' and r['H']=='30'};within={}
 for tf in P['transforms']:
  dif=[int(look[name,tau,tf]['capped_delay'])-int(look[name,tau,'level_upper']['capped_delay']) for name in names for tau in ['1001','2001']];within[tf]=dict(earlier_or_saved_miss=sum(x<0 for x in dif),tie=sum(x==0 for x in dif),later_or_new_miss=sum(x>0 for x in dif),miss_penalty=30)
 zero={}
 for s in units:
  b=json.loads((OUT/f"{s['name']}.json").read_text())
  for key,m in b['models'].items():
   e=zero.setdefault(key,dict(parents=0,zero_calibration_std=0));e['parents']+=1;e['zero_calibration_std']+=m['cal_std']==0
 result=dict(status='complete',aggregate=out,pairwise_common=pairs,xi_vs_own_level=within,calibration_zero_std=zero,proof='Latest45 cohort only; single-stage Xi never reads phase; stage-key contrast has privileged information; all outcomes retained; no formal final superiority claim.')
 save(ROOT/'reports/replay45_summary.json',result);(ROOT/'reports/replay45_summary.js').write_text('window.REPLAY45_DERIVATIVE_SUMMARY='+json.dumps(A.clean(result),ensure_ascii=False,separators=(',',':'))+';\n');A.export_csv(ROOT/'reports/replay45_aggregate.csv',out)
 print('Latest45 primary: budget10,H30',flush=True)
 for r in out:
  if r['scope']=='all' and r['budget']==10 and r['H']==30 and r['metric'] in ['xi','xi_stage','pixel_mse'] and r['transform'] in ['level_upper','rise_d1']:print(r,flush=True)
if __name__=='__main__':main()
