"""Independent numerical contracts, input hashes, missingness and causal alarms."""
from pathlib import Path
import csv,json,hashlib,math
from collections import Counter
import numpy as np
from analyze import transform,alarm,catalogue,fit,array
R=Path(__file__).resolve().parents[1];checks=Counter()
def verify(ok,label):
 if not ok:raise AssertionError(label)
 checks[label]+=1
def reference_score(a,kind,c):
 if kind=='level_upper':return a.copy()
 if kind=='level_abs':return np.abs(a-c)
 k=int(kind.rsplit('d',1)[1]);v=np.full(len(a),np.nan)
 for i in range(k,len(a)):
  if all(math.isfinite(x) for x in a[i-k:i+1]):v[i]=abs(a[i]-a[i-k])/k if kind.startswith('abs_') else (a[i]-a[i-k])/k
 return v
def reference_alarms(s,h,start=1001):
 if h is None:return []
 eligible=np.flatnonzero(np.isfinite(s)&(s>h)&(np.arange(len(s))+1>=start))+1;ans=[];j=0
 while j<len(eligible):
  t=int(eligible[j]);ans.append(t);j=int(np.searchsorted(eligible,t+31,side='left'))
 return ans
def reference_fit(s,budget):
 finite=s[np.isfinite(s)];n=len(finite)
 if n<100:return None
 best=None
 for h in np.r_[np.nextafter(finite.min(),-np.inf),np.unique(finite)]:
  ct=len(reference_alarms(s,float(h),1));rate=ct*1000/n
  if rate<=budget+1e-12:
   rank=(rate,float(h))
   if best is None or rank>best[0]:best=(rank,ct)
 return best
with (R/'reports/event_results.csv').open() as f:events={(r['name'],r['metric'],r['transform'],r['budget'],r['H'],r['switch']):r for r in csv.DictReader(f)}
for path in sorted((R/'data').glob('*_seed*.json')):
 b=json.loads(path.read_text());unit=b['spec']['name'];arch=R.parent/'soma_archived_signal_viewer_20261202/data'/f'{unit}.js';orig=json.loads(arch.read_text().split(',',1)[1].removesuffix(');\n'))
 for mid,values in b['raw'].items():
  a=array(values);verify(values==orig['series'][mid],'raw_archive_values_identical')
  center=float(np.nanmedian(a[500:1000]))
  for tr in ['level_upper','level_abs','rise_d1','abs_d1','rise_d5','abs_d5','rise_d10','abs_d10']:
   ident=mid+'::'+tr;m=b['models'][ident];s=reference_score(a,tr,center);verify(np.allclose(s,transform(a,tr,center),equal_nan=True),'independent_derivative')
   verify(np.allclose(s[:1800],reference_score(a[:1800],tr,center),equal_nan=True),'score_prefix_causality')
   cal=s[500:1000];vf=cal[np.isfinite(cal)];verify(np.array_equal(np.sort(vf),m['cal_values_sorted']),'calibration_prefix_only')
   verify(float(np.std(vf))==m['cal_std'],'calibration_std_exact')
   for budget in [5,10,20]:
    key=ident+'::'+str(budget);ft=m['fits'][str(budget)];h=ft['threshold'];times=reference_alarms(s,h);verify(times==b['alarms'][key],'independent_alarm_sequence')
    verify([t for t in times if t<=1800]==reference_alarms(s[:1800],h),'alarm_prefix_causality')
    ct=len(reference_alarms(cal,h,1));verify(ct==ft['alarms'] and ct*1000/len(vf)==ft['achieved'],'calibration_recurrence_exact')
    verify(ft['achieved']<=budget+1e-12,'budget_never_exceeded_in_calibration')
    verify((ft['achieved']>=budget/2)==(ft['status']=='target'),'under_target_status_preserved')
    for H in [10,30,100]:
     for tau in [1001,2001]:
      e=events[unit,mid,tr,str(budget),str(H),str(tau)];first=next((t for t in times if tau<=t<tau+H),None);verify((e['first_alarm']==('' if first is None else str(first))) and int(e['capped_delay'])==(H if first is None else first-tau),'event_window_half_open_and_delay')
    if mid in b['stable_raw']:
     ss=reference_score(array(b['stable_raw'][mid]),tr,center);verify(reference_alarms(ss,h)==b['stable_alarms'][key],'stable_alarm_sequence')
    if tr=='rise_d1' and budget==10:
     # Multiplication by an exact power of two changes units, not alarms.
     verify(reference_alarms(s*1024,h*1024)==times,'positive_unit_scale_invariance')
   if mid=='xi' and tr in ['rise_d1','abs_d5'] and unit in ['controlled_z2_seed0','dsprites_z4_seed10','cifar_z64_seed12']:
    for budget in [5,10,20]:
     best=reference_fit(cal,budget);ft=m['fits'][str(budget)];verify(best[0]==(ft['achieved'],ft['threshold']) and best[1]==ft['alarms'],'independent_exhaustive_threshold_optimum')
 verify((not b['stable_raw'])==(b['spec']['dataset']=='controlled'),'controlled_stable_not_fabricated')
for p,h in json.loads((R/'provenance/input_pins.json').read_text()).items():verify(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,'all_pinned_sources_unchanged')
# Missing intervals and threshold equality: never bridge null or use >=.
a=np.array([1,2,np.nan,4,5,6.]);verify(np.isnan(transform(a,'rise_d5',0)[-1]),'no_derivative_across_missing_interval')
verify(not alarm(np.ones(3000),1).any(),'threshold_is_strict_greater_than')
x=np.ones(3000);t=np.flatnonzero(alarm(x,0))+1;verify(np.diff(t).min()==31,'refractory_exactly_30_following_steps')
# Independent constant calibration case is explicitly under-target, no epsilon.
ct=np.zeros(500);th,co,n=catalogue(ct);z=fit(th,co,n,10);verify(z['status']=='under-target' and z['threshold']==0 and z['achieved']==0,'constant_calibration_not_relabelled_matched')
eq=json.loads((R/'reports/equivalence.json').read_text());verify(len(eq)==60 and all(e['equivalent_at_float32_tolerance'] for e in eq),'xi_clipped_lambda_relation_all60')
s=json.loads((R/'reports/summary.json').read_text());verify(s['calibration_zero_std']['xi::rise_d1']['zero_calibration_std']==27,'xi_zero_calibration_sd_27')
result=dict(status='PASS',checks=dict(checks),total_assertions=sum(checks.values()),independent_reference_implementation=True,source_hashes_unchanged=True,no_training=True)
(R/'reports/numerical_check.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
