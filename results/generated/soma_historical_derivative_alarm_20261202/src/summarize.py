import csv,json,statistics
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]
GE=defaultdict(list);GF=defaultdict(list)
def read(name):
 with (ROOT/'reports'/name).open() as f:return list(csv.DictReader(f))
def val(r,k):return float(r[k]) if r.get(k) not in ['',None] else None
def hit(r):return str(r['hit']).lower() in ['true','1']
def summarize(events,flows,unitset,mid,tr,budget,H,scope):
 key=(mid,tr,str(budget),str(H));ev=[r for r in GE[key] if r['name'] in unitset];fl=[r for r in GF[key] if r['name'] in unitset]
 n=len(ev);nh=sum(hit(r) for r in ev);delays=[int(r['delay']) for r in ev if hit(r)];alarms=sum(int(r['alarms']) for r in fl);den=sum(int(r['non_event_opportunities']) for r in fl);bad=sum(int(r['non_event_alarms']) for r in fl);st=[r for r in fl if r['stable_opportunities']!=''];ns=sum(int(r['stable_opportunities']) for r in st);nb=sum(int(r['stable_alarms']) for r in st)
 return dict(metric=mid,transform=tr,budget=budget,H=H,scope=scope,parents=len(fl),calibration_target_parents=sum(r['calibration_status']=='target' for r in fl),events=n,hits=nh,hit_rate=nh/n if n else None,zero_delay=sum(r['delay']=='0' for r in ev),misses=n-nh,conditional_delay_mean=statistics.mean(delays) if delays else None,conditional_delay_median=statistics.median(delays) if delays else None,capped_delay_mean=sum(int(r['capped_delay']) for r in ev)/n if n else None,all_monitoring_alarms=alarms,one_to_one_precision=nh/alarms if alarms else None,non_event_alarms=bad,non_event_opportunities=den,non_event_rate=1000*bad/den if den else None,stable_parents=len(st),stable_opportunities=ns,stable_alarms=nb,stable_FAR=1000*nb/ns if ns else None)
def main():
 events=read('event_results.csv');flows=read('flow_results.csv');fits=read('calibration.csv');metrics=list(dict.fromkeys(r['metric'] for r in fits));transforms=list(dict.fromkeys(r['transform'] for r in fits));units={r['name'] for r in fits};allrows=[]
 for r in events:GE[r['metric'],r['transform'],r['budget'],r['H']].append(r)
 for r in flows:GF[r['metric'],r['transform'],r['budget'],r['H']].append(r)
 for mid in metrics:
  for tr in transforms:
   for budget in [5,10,20]:
    for H in [10,30,100]:
     for scope in ['all','images','controlled','dsprites','shapes3d','cifar']:
      subset=units if scope=='all' else {r['name'] for r in fits if (r['dataset']!='controlled' if scope=='images' else r['dataset']==scope)}
      allrows.append(summarize(events,flows,subset,mid,tr,budget,H,scope))
 pair=[]
 scopes=['all','images','controlled','dsprites','shapes3d','cifar']
 scope_units={scope:(units if scope=='all' else {r['name'] for r in fits if (r['dataset']!='controlled' if scope=='images' else r['dataset']==scope)}) for scope in scopes}
 for mid in metrics:
  if mid=='xi':continue
  for tr in transforms:
   for budget in [5,10,20]:
    common={r['name'] for r in fits if r['metric']=='xi' and r['transform']==tr and int(r['budget'])==budget and r['status']=='target'}&{r['name'] for r in fits if r['metric']==mid and r['transform']==tr and int(r['budget'])==budget and r['status']=='target'}
    for H in [10,30,100]:
     for scope in scopes:
      subset=common&scope_units[scope]
      pair.append(dict(candidate=mid,transform=tr,budget=budget,H=H,scope=scope,common_calibration_parents=len(subset),units=sorted(subset),xi=summarize(events,flows,subset,'xi',tr,budget,H,scope),candidate_result=summarize(events,flows,subset,mid,tr,budget,H,scope)))
 lookup={(r['name'],r['switch'],r['transform']):r for r in events if r['metric']=='xi' and r['budget']=='10' and r['H']=='30'};within={}
 for tr in transforms:
  wins=ties=losses=0
  for name in units:
   for tau in ['1001','2001']:
    base=lookup[name,tau,'level_upper'];new=lookup[name,tau,tr];d=int(new['capped_delay'])-int(base['capped_delay']);wins+=d<0;ties+=d==0;losses+=d>0
  within[tr]=dict(earlier_or_saved_miss=wins,tie=ties,later_or_new_miss=losses,miss_penalty=30)
 zero={}
 for path in (ROOT/'data').glob('*_seed*.json'):
  b=json.loads(path.read_text())
  for name,m in b['models'].items():
   entry=zero.setdefault(name,dict(parents=0,zero_calibration_std=0));entry['parents']+=1;entry['zero_calibration_std']+=m['cal_std']==0
 result=dict(status='complete',aggregate=allrows,pairwise_common=pair,xi_vs_own_level=within,calibration_zero_std=zero,proof='No confirmatory superiority claim: historical true-stage whitening; already-viewed data; calibration/coverage budgets may not match; dependent lambda max; no controlled stable control; restricted candidate pool.')
 (ROOT/'reports/summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
 (ROOT/'reports/summary.js').write_text('window.DERIVATIVE_SUMMARY='+json.dumps(result,ensure_ascii=False,separators=(',',':'),allow_nan=False)+';\n')
 with (ROOT/'reports/aggregate.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
 print('PRIMARY budget10,H30')
 for tr in ['level_upper','rise_d1','abs_d1','rise_d5','abs_d5']:
  for mid in ['xi','pixel_mse','kl','lambda_max']:
   r=next(r for r in allrows if r['scope']=='all' and r['metric']==mid and r['transform']==tr and r['budget']==10 and r['H']==30);print(mid,tr,r['hits'],r['events'],'cap',r['capped_delay_mean'],'stableFAR',r['stable_FAR'],'cal',r['calibration_target_parents'])
 print('Xi vs own level',within);print('Xi std0',zero.get('xi::rise_d1'))
if __name__=='__main__':main()
