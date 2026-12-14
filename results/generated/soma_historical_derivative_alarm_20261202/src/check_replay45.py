"""Independent arithmetic/alarm checks for the45-parent derivative extension."""
import json,csv,math,statistics,hashlib,collections
from pathlib import Path
import numpy as np
import analyze as A
ROOT=Path(__file__).resolve().parents[1];NATIVE=ROOT.parent/'soma_native_ema_value_validation_20261202';C=collections.Counter()
def check(value,label):
 if not value:raise AssertionError(label)
 C[label]+=1
def transform(a,kind,center):
 if kind=='level_upper':return list(a)
 if kind=='level_abs':return [None if x is None else abs(x-center) for x in a]
 k=int(kind.split('d')[-1]);out=[None]*len(a)
 for i in range(k,len(a)):
  if all(v is not None and math.isfinite(v) for v in a[i-k:i+1]):
   d=(a[i]-a[i-k])/k;out[i]=abs(d) if kind.startswith('abs_') else d
 return out
def fire(a,h,start=1001):
 if h is None:return []
 out=[];next_allowed=start
 for t in range(start,len(a)+1):
  v=a[t-1]
  if t>=next_allowed and v is not None and math.isfinite(v) and v>h:out.append(t);next_allowed=t+31
 return out
def main():
 manifest=json.loads((ROOT/'data/replay45_manifest.json').read_text());p=manifest['plan'];fits_index={};ev_index={}
 for f,label in [('replay45_event_results.csv','event'),('replay45_calibration.csv','cal')]:
  with (ROOT/'reports'/f).open() as fp:rr=list(csv.DictReader(fp))
  if label=='event':ev_index={(r['name'],r['metric'],r['transform'],r['budget'],r['H'],r['switch']):r for r in rr}
  else:fits_index={(r['name'],r['metric'],r['transform'],r['budget']):r for r in rr}
 for spec in manifest['units']:
  b=json.loads((ROOT/'data/replay45'/f"{spec['name']}.json").read_text());u=spec['source_name'];original=json.loads((NATIVE/'data'/f'single_stage__{u}.json').read_text())
  for role,key in [('hval-changing','raw'),('stable-alarm-coverage','stable_raw')]:
   d=original['branches'][role];check(b[key]['xi']==d['blind'][:3000],'single_stage_raw_equals_exact_replay');check(b[key]['xi_stage']==d['stage'][:3000],'stage_contrast_equals_same_parent_replay');check(b[key]['pixel_mse']==d['mse'][:3000],'MSE_equals_same_parent_replay')
   edge=4.0 if spec['dataset']=='controlled' else (1+math.sqrt(2))**2
   for x,l in zip(b[key]['xi'],b[key]['lambda_max']):
    if x is not None and l is not None:check(abs(x-max(l-edge,0))<=5e-5+1e-6*abs(x),'absolute_MP_peak_identity')
  for mid in p['metrics']:
   raw=b['raw'][mid];center=statistics.median(x for x in raw[500:1000] if x is not None)
   for tf in p['transforms']:
    ident=mid+'::'+tf;m=b['models'][ident];score=transform(raw,tf,center);stable=transform(b['stable_raw'][mid],tf,center);arr=A.transform(np.array(raw,float),tf,center).tolist();check(all((x is None and not math.isfinite(y)) or x==y for x,y in zip(score,arr)),'independent_derivative_all_points');cal=score[500:1000];finite=sorted(x for x in cal if x is not None);check(finite==m['cal_values_sorted'],'calibration_only_501_1000');check(center==m['center'],'independent_calibration_median')
    for budget in [5,10,20]:
     fit=m['fits'][str(budget)];h=fit['threshold'];cal_ticks=fire(cal,h,start=1);rate=len(cal_ticks)*1000/len(finite);check(rate==fit['achieved'] and len(cal_ticks)==fit['alarms'] and rate<=budget,'independent_calibration_alarm_count_and_budget');check(fit['status']==('target' if rate>=budget/2 else 'under-target'),'under_target_not_discarded');actual=fire(score,h);normal=fire(stable,h);check(actual==b['alarms'][ident+'::'+str(budget)],'independent_exact_alarm_sequence');check(normal==b['stable_alarms'][ident+'::'+str(budget)],'independent_stable_alarm_sequence')
     for H in [10,30,100]:
      for tau in [1001,2001]:
       row=ev_index[spec['name'],mid,tf,str(budget),str(H),str(tau)];tt=[t for t in actual if tau<=t<tau+H];first=tt[0] if tt else None;check(row['hit']==str(bool(tt)) and row['first_alarm']==('' if first is None else str(first)) and int(row['capped_delay'])==(H if first is None else first-tau),'independent_switch_matching_and_miss_penalty')
    # Pure-Python exhaustive threshold optimum on a fixed small audit subset.
    if u=='product_fourier_z4_seed201' and mid in ['xi','pixel_mse'] and tf in ['level_upper','rise_d1']:
     hs=[np.nextafter(finite[0],-np.inf)]+sorted(set(finite));catalogue=[(h,len(fire(cal,h,1))*1000/len(finite)) for h in hs]
     for budget in [5,10,20]:
      best=min(((h,v) for h,v in catalogue if v<=budget),key=lambda x:(budget-x[1],-x[0]));check(best[0]==m['fits'][str(budget)]['threshold'],'independent_exhaustive_threshold_optimum')
  check(len(b['stable_raw']['xi'])==3000,'controlled_stable_real_source_retained')
 for path,h in json.loads((ROOT/'provenance/replay45_input_pins.json').read_text()).items():check(hashlib.sha256(Path(path).read_bytes()).hexdigest()==h,'all_replay_sources_unchanged')
 frozen=json.loads((ROOT/'provenance/replay45_freeze.json').read_text())
 for path,h in frozen.items():check(hashlib.sha256(Path(path).read_bytes()).hexdigest()==h,'historical_results_and_frozen_rules_unchanged')
 hist=json.loads((ROOT/'reports/summary.json').read_text());new=json.loads((ROOT/'reports/replay45_summary.json').read_text());check(all(r['parents']==60 for r in hist['aggregate'] if r['scope']=='all' and r['metric']=='xi'),'historical60_not_pooled');check(all(r['parents']==45 and r['events']==90 and r['stable_parents']==45 for r in new['aggregate'] if r['scope']=='all'),'new45_not_pooled_and_all_stable_retained')
 for r in new['aggregate']:
  if r['events']:check(r['hits']+r['misses']==r['events'],'aggregate_event_denominator')
  if r['all_monitoring_alarms']:check(r['one_to_one_precision']==r['hits']/r['all_monitoring_alarms'],'aggregate_precision_denominator')
 A.save(ROOT/'reports/replay45_numerical_check.json',dict(status='PASS',checks=C,total=sum(C.values()),parents=45,switches=90,new_training=False,independent_alarm_implementation=True,history_preserved=True,cohorts_not_pooled=True))
 print('Latest45 numeric checks PASS',sum(C.values()),flush=True)
if __name__=='__main__':main()
