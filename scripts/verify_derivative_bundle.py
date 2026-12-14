"""Portable independent checks of archived derivative raw values and alarm records.

Uses only stdlib; never imports archived analysis code or reads external model assets.
Default: all45,3 primary D1 indicators,budget10,H30, including exhaustive calibration.
--full: all45,10 indicators,8 transforms,3 budgets,3 horizons; no new fitting.
"""
from pathlib import Path
import argparse,collections,csv,hashlib,json,math,statistics,time
REPO=Path(__file__).resolve().parents[1]
ROOT=REPO/'results/generated/soma_historical_derivative_alarm_20261202'
OUT=REPO/'reports/local/xi_derivative_publication_20261214'
C=collections.Counter()
def check(ok,key):
 if not ok:raise AssertionError(key)
 C[key]+=1
def finite(v):return v is not None and math.isfinite(v)
def transform(a,kind,center):
 if kind=='level_upper':return list(a)
 if kind=='level_abs':return [abs(v-center) if finite(v) else None for v in a]
 lag=int(kind.rsplit('d',1)[1]);out=[None]*len(a)
 for i in range(lag,len(a)):
  if all(finite(v) for v in a[i-lag:i+1]):
   d=(a[i]-a[i-lag])/lag;out[i]=abs(d) if kind.startswith('abs_') else d
 return out
def fire(a,h,start=1001):
 if h is None:return []
 times=[];eligible=start
 for t in range(start,len(a)+1):
  if t>=eligible and finite(a[t-1]) and a[t-1]>h:times.append(t);eligible=t+31
 return times
def main():
 arg=argparse.ArgumentParser();arg.add_argument('--full',action='store_true');args=arg.parse_args();start=time.monotonic()
 manifest=json.loads((OUT/'source_manifest.json').read_text())
 for name,row in manifest['files'].items():
  data=(ROOT/name).read_bytes();check(len(data)==row['bytes'],'archived_file_length');check(hashlib.sha256(data).hexdigest()==row['sha256'],'archived_file_sha256')
 plan=json.loads((ROOT/'data/replay45_manifest.json').read_text());specs=plan['units'];check(len(specs)==45,'complete45_parent_count')
 summary=json.loads((ROOT/'reports/replay45_summary.json').read_text());primary={m:collections.Counter() for m in ['xi','xi_stage','pixel_mse']}
 metrics=plan['plan']['metrics'] if args.full else list(primary)
 transforms=plan['plan']['transforms'] if args.full else ['rise_d1']
 budgets=[5,10,20] if args.full else [10];horizons=[10,30,100] if args.full else [30]
 # CSV event records are checked against independent per-event matching, not just totals.
 with (ROOT/'reports/replay45_event_results.csv').open() as f:
  events={(r['name'],r['metric'],r['transform'],int(r['budget']),int(r['H']),int(r['switch'])):r for r in csv.DictReader(f) if r['metric'] in metrics and r['transform'] in transforms and int(r['budget']) in budgets and int(r['H']) in horizons}
 for spec in specs:
  b=json.loads((ROOT/'data/replay45'/(spec['name']+'.json')).read_text())
  for mid in metrics:
   raw=b['raw'][mid];normal=b['stable_raw'][mid];check(len(raw)==len(normal)==3000,'complete3000_raw_and_stable')
   center=statistics.median(v for v in raw[500:1000] if finite(v))
   for tf in transforms:
    key=mid+'::'+tf;model=b['models'][key];score=transform(raw,tf,center);stable=transform(normal,tf,center);cal=score[500:1000];values=sorted(v for v in cal if finite(v))
    check(values==model['cal_values_sorted'] and center==model['center'],'independent_calibration_input')
    for budget in budgets:
     fit=model['fits'][str(budget)];h=fit['threshold'];cal_times=fire(cal,h,start=1);rate=len(cal_times)*1000/len(values)
     check(rate==fit['achieved'] and len(cal_times)==fit['alarms'] and rate<=budget,'independent_calibration_budget')
     check(fit['status']==('target' if rate>=budget/2 else 'under-target'),'unreachable_target_retained')
     if mid in primary and tf=='rise_d1' and budget==10:
      thresholds=[math.nextafter(values[0],-math.inf)]+sorted(set(values));candidates=[]
      for threshold in thresholds:
       r=len(fire(cal,threshold,start=1))*1000/len(values)
       if r<=budget:candidates.append((budget-r,-threshold,threshold))
      check(min(candidates)[2]==h,'independent_exhaustive_primary_threshold')
     actual=fire(score,h);null=fire(stable,h)
     check(actual==b['alarms'][key+'::'+str(budget)],'independent_complete_alarm_sequence')
     check(null==b['stable_alarms'][key+'::'+str(budget)],'independent_complete_stable_alarms')
     for H in horizons:
      hits=0
      for tau in [1001,2001]:
       matching=[t for t in actual if tau<=t<tau+H];first=matching[0] if matching else None;hits+=int(first is not None)
       r=events[spec['name'],mid,tf,budget,H,tau]
       check(r['hit']==str(bool(matching)) and r['first_alarm']==('' if first is None else str(first)) and int(r['capped_delay'])==(H if first is None else first-tau),'independent_event_match_and_miss_penalty')
      if mid in primary and tf=='rise_d1' and budget==10 and H==30:
       primary[mid].update(parents=1,events=2,hits=hits,alarms=len(actual),stable_alarms=len(null),stable_opportunities=sum(finite(v) for v in stable[1000:]))
 table=[]
 for mid,v in primary.items():
  r=next(r for r in summary['aggregate'] if (r['metric'],r['transform'],r['budget'],r['H'],r['scope'])==(mid,'rise_d1',10,30,'all'))
  check(v['parents']==45 and v['events']==90,'primary_common_denominators')
  for calc,saved in [('hits','hits'),('alarms','all_monitoring_alarms'),('stable_alarms','stable_alarms'),('stable_opportunities','stable_opportunities')]:check(v[calc]==r[saved],'primary_saved_aggregate_'+calc)
  precision=v['hits']/v['alarms'];far=v['stable_alarms']*1000/v['stable_opportunities']
  check(precision==r['one_to_one_precision'] and far==r['stable_FAR'],'precision_and_stable_FAR_units')
  table.append(dict(metric=mid,**dict(v),one_to_one_precision=precision,stable_FAR_per1000_training_steps=far))
 report=dict(status='PASS',mode='all-registered-variants' if args.full else 'primary-D1',checked_files=len(manifest['files']),checks=dict(C),total_checks=sum(C.values()),primary=table,cohorts_not_pooled=True,no_external_models_loaded=True,new_training_updates=0,new_thresholds_adopted=0,browser_visual_acceptance=False,seconds=time.monotonic()-start)
 OUT.mkdir(parents=True,exist_ok=True);dest=OUT/('portable_validation_full.json' if args.full else 'portable_validation.json');dest.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False))
if __name__=='__main__':main()
