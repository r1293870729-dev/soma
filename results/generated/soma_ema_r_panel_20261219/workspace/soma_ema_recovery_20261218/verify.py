"""Independent checks from the numerator and denominator for every class. Standard library only."""
from assets import *
from math import isclose,log
from collections import defaultdict,Counter
from statistics import mean
def near(x,y):
 assert isclose(float(x),float(y),rel_tol=2e-12,abs_tol=1e-9),(x,y)
def index(file,ks):
 out={}
 for v in csvread(REPORT/(file+'.csv')):
  k=tuple(int(v[key])if key in ('seed','stage','k','threshold')else v[key]for key in ks.split())
  assert k not in out,(file,k)
  out[k]=v
 return out
def integral(p):
 ks=sorted(p)
 return sum(z*((ks[i+1]if i+1<len(ks)else k)-(ks[i-1]if i else k))for i,k in enumerate(ks)for z in [p[k]])/(2*(ks[-1]-ks[0]))
def state(g,th):
 # Alternating states reconstructed as a run-length count, excluding the irregular day-1 sample.
 bad=good=0
 drop=restore=''
 for k in range(50,501,50):
  if not drop:
   bad=bad+1 if g[k]>th else 0
   if bad==2:drop=str(k)
  else:
   good=good+1 if g[k]<=th else 0
   if good==2:
    restore=str(k);break
 return ('no_sustained_drop' if not drop else 'recovered' if restore else 'censored',drop,restore)
def test():
 assert state({50*k:0 for k in range(1,11)},2)==('no_sustained_drop','','')
 assert state({50*k:(3 if k<=2 else 2)for k in range(1,11)},2)==('recovered','100','200')
 assert state({50*k:(3 if k>=9 else 1)for k in range(1,11)},2)==('censored','500','')
 near(integral({0:0,1:1,50:50,500:500}),250)
def crosscheck():
 test()
 lock=sha(REG/'lock.json')
 for p,v in read(REG/'lock.json').items():assert sha(ROOT/p)==v,p
 cfg=plan()
 report=read(REPORT/'results.json')
 assert report['complete'] and report['n']==len(cfg['seeds'])*len(cfg['datasets'])
 tag='source seed stage method'
 obs=index('measured',tag+' k');scores=index('task_scores',tag+' k task')
 events=index('states',tag+' threshold');summary=index('transitions',tag)
 byseed=index('by_seed','dataset seed method');dsmeans=index('by_dataset','dataset method')
 prior=csvread(ROOT/'evidence/gate_ledger.csv')
 logbook=csvread(ROOT/'evidence/training.csv')
 assert len(logbook)==3*len(cfg['cases'])
 gate=read(ROOT/'evidence/gate.json')
 assert len(prior)==gate['total']
 for e in prior:
  g=min(float(e['pre']),float(e['null']))-float(e['grow'])
  d=int(e['d']);h=int(e['h'])
  u=(log(d+2)-log(d+1)+.5*(3*h+2)*log(2048))/2048
  near(u,e['U']);near(g,e['G']);near(u*.00016,e['P3'])
  assert int(g>u*.00016)==int(e['accepted'])
 proof=[];unique=0;classes=0;counts=Counter();cells=defaultdict(list);shared=0;views=0;checked=0
 for c in cfg['cases']:
  key=group_id(c);ds=c['dataset'];f=c['source'];s=c['seed']
  p=ROOT/'raw'/key/'done.json';r=read(p);q=read(ROOT/'score'/key/'done.json')
  assert r['lock']==q['lock']==lock and q['raw']==sha(p) and key==q['case']==r['case']
  assert c['role']==q['pool'] and set(q['scores'])==set(r['store'])
  unique+=len(r['store']);shared+=r['replay_steps']
  check=[v for v in logbook if v['source']==f and int(v['seed'])==s]
  assert len(check)==3 and all(len({a[t]for a in check})==1 for t in ['N','init','data_order'])
  for a in arms:
   m=r['terminal'][a];ref=c['arms'][a];acts=r['actions'][a]
   assert m==ref['model']==next(v['hash']for v in check if v['method']==a)
   assert int(ref['N'])==len(acts)and int(ref['accepted'])==sum(t['accepted']for t in acts)
   assert [(v['at'],int(v['accepted']))for v in acts]==[(int(v['t']),int(v['accepted']))for v in prior if v['source']==f and int(v['seed'])==s and v['method']==a]
   counts[a]+=len(acts)
   proof.append(dict(source=f,dataset=ds,seed=s,method=a,model=m,original_model=ref['model'],pool=q['pool'],order=check[0]['data_order'],init=check[0]['init'],matched_steps=3000,grid_n=len(r['checkpoints'][a]),requests=len(acts),accepted=ref['accepted'],log_hash=ref['trajectory_sha256']))
   for j,tau in enumerate(c['edges'],2):
    ident=(f,s,j,a);base={};old={};new={};allseen={};gaps={}
    for k in [0,1]+list(range(50,501,50)):
     t=tau-1+k
     digest=r['checkpoints'][a][str(t)];point=obs.pop(ident+(k,));z=q['scores'][digest]
     within=[v for v in acts if tau<=v['at']<=t]
     assert point['model']==digest and int(point['t'])==t and int(point['updates'])==len(within)*40
     assert int(point['accepted'])==sum(x['accepted']for x in within)
     assert int(point['dim'])==8+sum(v['accepted'] for v in acts if v['at']<=t)
     got={}
     for name,e in z.items():
      vr=scores.pop(ident+(k,name));hits=e['hits'];sup=e['support'];classes+=len(hits)
      assert len(sup)==len(hits)==int(vr['classes'])and sum(sup)==512 and all(0<=i<=n and n>0 for i,n in zip(hits,sup))
      assert int(name[1])==e['phase'] and e['phase']<=j-(k==0)
      assert vr['role']==('new_stage'if e['phase']==j else'old')
      assert vr['model']==digest
      b=100*sum(i/n for i,n in zip(hits,sup))/len(hits)
      near(b,vr['BA']);near(b,e['BA']);got[name]=b
      checked+=1
     if k==0:base=got
     assert base.keys()<=got.keys()
     old[k]=mean(got[i]for i in base)
     gaps[k]=mean(max(0,x-got[i])for i,x in base.items())
     near(old[k],point['old']);near(gaps[k],point['gap'])
     if k:
      new[k]=mean(got[i]for i in got.keys()-base.keys())
      allseen[k]=mean(got.values())
      near(allseen[k],point['seen']);near(new[k],point['new'])
     else:assert not point['seen']and not point['new']
     views+=1
    result=summary.pop(ident)
    v=dict(deficit=integral(gaps),old_auc=integral(old),new_auc=integral(new),seen_auc=integral(allseen),base=old[0],gap500=gaps[500],old500=old[500],seen500=allseen[500],new500=new[500])
    for k,value in v.items():near(value,result[k])
    cells[(ds,s,a)].append(v)
    for h in (1,2,5):
     er=events.pop(ident+(h,));got_state=state(gaps,h)
     assert got_state==tuple(er[i]for i in ('state','confirm','recovered_at')),(got_state,er)
 assert not obs and not scores and not summary and not events and len(set(counts.values()))==1
 assert report['models']==len(proof) and report['measurements']==checked and report['observations']==views
 for key,cols in cells.items():
  assert len(cols)==(4 if key[0]=='controlled'else 2)
  for k in cols[0]:near(mean(x[k] for x in cols),byseed[key][k])
 for (ds,a),values in dsmeans.items():
  for k in cols[0]:
   mat=[mean(r[k]for r in vs)for (d,s,arm),vs in cells.items() if a==arm and ds in ('all',d)]
   near(mean(mat),values[k])
 write_csv(REPORT/'replay_proofs.csv',proof)
 stats=dict(protocol=lock,terminal_digests=len(proof),covered_main_steps=3000*len(proof),computed_main_steps=shared,matched_groups=report['n'],requests_per_method=counts,unique_checkpoints=unique,positions=views,task_scores=checked,class_ratios_checked=classes,native_traces=bool(P.exists()))
 print(stats);save(REPORT/'verified.json',stats)
if __name__=='__main__':crosscheck()

