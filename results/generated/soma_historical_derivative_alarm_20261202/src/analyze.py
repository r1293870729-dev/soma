"""Causal score transforms and frozen-prefix alarms; read-only historical assets."""
from pathlib import Path
import json,csv,hashlib,time,math,sys
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[1];ARCH=ROOT.parent/'soma_archived_signal_viewer_20261202';BASE=ROOT.parent
P=json.loads((ROOT/'configs/plan.json').read_text());PINS={}
def pin(path):
 path=Path(path);h=hashlib.sha256(path.read_bytes()).hexdigest();PINS[str(path)]=h;return path
def clean(a):
 if isinstance(a,np.ndarray):return clean(a.tolist())
 if isinstance(a,dict):return {k:clean(v) for k,v in a.items()}
 if isinstance(a,(tuple,list)):return [clean(v) for v in a]
 if isinstance(a,(float,np.floating)):return float(a) if np.isfinite(a) else None
 if isinstance(a,(bool,np.bool_)):return bool(a)
 if isinstance(a,(int,np.integer)):return int(a)
 return a
def save(p,o):p.write_text(json.dumps(clean(o),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
def array(v):return np.array([np.nan if x is None else x for x in v],float)
def read(path):
 with pin(path).open() as f:return list(csv.DictReader(f))
def transform(raw,kind,center):
 a=np.asarray(raw,float)
 if kind=='level_upper':return a.copy()
 if kind=='level_abs':return np.abs(a-center)
 lag=int(kind.rsplit('d',1)[1]);out=np.full_like(a,np.nan);good=np.isfinite(a);cnt=np.convolve(good.astype(int),np.ones(lag+1,int),'valid');ok=cnt==lag+1
 delta=(a[lag:]-a[:-lag])/lag;delta[~ok]=np.nan;out[lag:]=np.abs(delta) if kind.startswith('abs_') else delta
 return out
def alarm(score,threshold,start=1001,refractory=30):
 flags=np.zeros(len(score),bool)
 if threshold is None:return flags
 last=-10**9
 for i in range(start-1,len(score)):
  if i+1-last<=refractory:continue
  if np.isfinite(score[i]) and score[i]>threshold:flags[i]=True;last=i+1
 return flags
def catalogue(cal):
 finite=np.isfinite(cal);u=np.unique(cal[finite]);n=int(finite.sum())
 if n<100:return None,None,n
 th=np.r_[np.nextafter(u[0],-np.inf),u];last=np.full(len(th),-10**9,int);counts=np.zeros(len(th),int)
 for i,v in enumerate(cal):
  if not np.isfinite(v):continue
  fire=(i-last>30)&(v>th);counts[fire]+=1;last[fire]=i
 return th,counts,n
def fit(th,counts,n,budget):
 if th is None:return dict(status='unavailable',threshold=None,achieved=None,n=n,alarms=None)
 rates=counts*1000/n;ok=np.flatnonzero(rates<=budget+1e-12);j=min(ok,key=lambda j:(budget-rates[j],-th[j]));rate=float(rates[j])
 return dict(status='target' if rate>=budget/2 else 'under-target',threshold=float(th[j]),achieved=rate,n=n,alarms=int(counts[j]))
def stable_raw(c):
 if c['dataset']=='controlled':return {},{}
 ds=c['dataset'];d=c['dimension'];unit=c['name'];parent=(BASE/'soma_lowdim_switch_probe_20261117/results/lowdim_switch_001' if d in [2,4] else BASE/'soma_all_datasets_3000_multidim_20261116/results/all_3000_001')/unit/'stable'
 raw={k:array(c['series'][k])[:1000].tolist()+[np.nan]*2000 for k in P['metrics'] if k in c['series']};raw={k:np.array(v,float) for k,v in raw.items()};eligible=np.zeros(3000,bool);eligible[:1000]=c['xi_eligible'][:1000]
 rr=read(parent/'trajectory.csv')
 for r in rr:
  t=int(r['step'])-1
  for k in ['pixel_mse','reconstruction','kl','objective']:raw[k][t]=float(r[k])
 rr=read(parent/'legacy_every_batch.csv')
 for r in rr:
  t=int(r['step'])-1;ready=str(r['eligible']).lower()=='true';eligible[t]=ready
  for k,src in [('xi','xi'),('lambda_max','lambda_max'),('spike_rank','spike_rank'),('white_trace','whitened_covariance_trace'),('ema_trace','trace_baseline')]:
   if k in raw:raw[k][t]=float(r[src]) if ready and r.get(src) not in ['',None] else np.nan
 return raw,dict(first_ready=int(np.flatnonzero(eligible[1000:])[0]+1001) if eligible[1000:].any() else None,eligible_after1000=int(eligible[1000:].sum()))
def evaluate(score,flags,H):
 t=np.arange(1,len(score)+1);monitor=(t>=1001)&np.isfinite(score);eventmask=np.zeros(len(t),bool);events=[]
 for tau in [1001,2001]:
  window=(t>=tau)&(t<tau+H);eventmask|=window;ts=t[flags&window];first=int(ts[0]) if len(ts) else None
  events.append(dict(switch=tau,hit=first is not None,first_alarm=first,delay=None if first is None else first-tau,capped_delay=H if first is None else first-tau,post_peak=float(np.nanmax(score[window])) if np.isfinite(score[window]).any() else None))
 outside=monitor&~eventmask;total=int((flags&monitor).sum());matched=sum(e['hit'] for e in events);n=int(outside.sum());bad=int((flags&outside).sum())
 return events,dict(alarms=total,matched=matched,precision=matched/total if total else None,non_event_alarms=bad,non_event_opportunities=n,non_event_alarm_rate=1000*bad/n if n else None)
def export_csv(path,rr):
 if not rr:return
 keys=list(dict.fromkeys(k for r in rr for k in r))
 with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rr)
def main():
 bundled='--bundled' in sys.argv
 started=time.monotonic();manifest=json.loads(pin((ROOT if bundled else ARCH)/'data/manifest.json').read_text());unit_specs=[u for u in manifest['units'] if u['seed']!='mean3'];event_rows=[];flow_rows=[];fits=[];windows=[];equivalences=[];units=[]
 for i,spec in enumerate(unit_specs):
  if bundled:
   saved=json.loads(pin(ROOT/'data'/f'{spec["name"]}.json').read_text());c=dict(**saved['spec'],series={**saved['raw'],**saved['probes']},methods={**saved['methods'],**saved['probe_methods']},probe_default=list(saved['probe_methods']));st={k:array(v) for k,v in saved['stable_raw'].items()};st_meta=saved['stable_meta']
  else:
   source=pin(ARCH/'data'/f'{spec["name"]}.js');c=json.loads(source.read_text().split(',',1)[1].removesuffix(');\n'));st,st_meta=stable_raw(c)
  unit=c['name'];units.append(spec);raw={k:array(c['series'][k]) for k in P['metrics'] if k in c['series']};bundle=dict(spec=spec,methods={k:c['methods'][k] for k in raw},raw=raw,stable_raw=st,stable_meta=st_meta,probe_methods={k:c['methods'][k] for k in c['probe_default']},probes={k:c['series'][k] for k in c['probe_default']},models={},alarms={},stable_alarms={})
  edge=4. if spec['dataset']=='controlled' else (1+np.sqrt(2))**2;good=np.isfinite(raw['xi'])&np.isfinite(raw['lambda_max']);error=np.abs(raw['xi'][good]-np.maximum(raw['lambda_max'][good]-edge,0));equivalences.append(dict(**spec,n=int(good.sum()),max_absolute_error=float(error.max()),equivalent_at_float32_tolerance=bool(np.all(error<=5e-5+1e-6*np.abs(raw['xi'][good])))))
  for mid,a in raw.items():
   ref=a[500:1000];center=float(np.nanmedian(ref));
   for tr in P['transforms']:
    ident=mid+'::'+tr;s=transform(a,tr,center);scal=s[500:1000];values=scal[np.isfinite(scal)];th,counts,n=catalogue(scal);ss=transform(st[mid],tr,center) if mid in st else None
    model=dict(metric=mid,transform=tr,center=center,cal_mean=float(values.mean()) if len(values) else None,cal_std=float(values.std()) if len(values) else None,cal_median=float(np.median(values)) if len(values) else None,cal_values_sorted=np.sort(values),fits={})
    for budget in P['primary_alarm']['budget_sensitivity']:
     fit0=fit(th,counts,n,budget);model['fits'][str(budget)]=fit0;fits.append(dict(**spec,metric=mid,transform=tr,budget=budget,**fit0));flags=alarm(s,fit0['threshold']);bundle['alarms'][ident+'::'+str(budget)]=(np.flatnonzero(flags)+1).tolist()
     if ss is not None:
      sf=alarm(ss,fit0['threshold']);bundle['stable_alarms'][ident+'::'+str(budget)]=(np.flatnonzero(sf)+1).tolist();op=np.isfinite(ss[1000:]);stable_n=int(op.sum());stable_f=int(sf[1000:].sum());stable_rate=stable_f*1000/stable_n if stable_n else None
     else:stable_n=stable_f=stable_rate=None
     for H in P['events']['post_sensitivity']:
      ev,flow=evaluate(s,flags,H)
      for e in ev:event_rows.append(dict(**spec,metric=mid,transform=tr,budget=budget,H=H,calibration_status=fit0['status'],**e))
      flow_rows.append(dict(**spec,metric=mid,transform=tr,budget=budget,H=H,calibration_status=fit0['status'],calibration_rate=fit0['achieved'],stable_alarms=stable_f,stable_opportunities=stable_n,stable_FAR=stable_rate,**flow))
    bundle['models'][ident]=model
    for tau in ([1001,2001] if tr=='level_upper' else []):
     ix=np.arange(tau-31,tau+30)-1;der=transform(a,'rise_d1',center);cald=der[500:1000];sd=float(np.nanstd(cald));post=np.arange(tau-1,tau+29)
     windows.append(dict(**spec,metric=mid,switch=tau,raw_first_slope=float(der[tau-1]) if np.isfinite(der[tau-1]) else None,post30_max_rising_slope=float(np.nanmax(der[post])) if np.isfinite(der[post]).any() else None,cal_derivative_sd=sd,standardized_first_slope=(float((der[tau-1]-np.nanmean(cald))/sd) if sd>0 and np.isfinite(der[tau-1]) else None)))
  save(ROOT/'data'/f'{unit}.json',bundle);(ROOT/'data'/f'{unit}.js').write_text('window.registerDerivative('+json.dumps(unit)+','+json.dumps(clean(bundle),ensure_ascii=False,allow_nan=False,separators=(',',':'))+');\n')
  print('derivative analyzed',i+1,'/60',unit,flush=True)
 export_csv(ROOT/'reports/event_results.csv',event_rows);export_csv(ROOT/'reports/flow_results.csv',flow_rows);export_csv(ROOT/'reports/calibration.csv',fits);export_csv(ROOT/'reports/slope_results.csv',windows);save(ROOT/'reports/equivalence.json',equivalences);save(ROOT/'provenance'/('bundled_input_pins.json' if bundled else 'input_pins.json'),PINS)
 summary=dict(status='complete',parents=60,paired_stable_controls=45,metrics=P['metrics'],transforms=P['transforms'],budgets=[5,10,20],horizons=[10,30,100],event_rows=len(event_rows),flow_rows=len(flow_rows),calibration_rows=len(fits),elapsed_seconds=time.monotonic()-started,no_training=True)
 save(ROOT/'reports/analysis_check.json',summary);save(ROOT/'data/manifest.json',dict(units=units,plan=P));(ROOT/'data/manifest.js').write_text('window.DERIVATIVE_MANIFEST='+json.dumps(dict(units=units,plan=P),ensure_ascii=False,separators=(',',':'))+';\n');print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
