from pathlib import Path
import csv,json,os,hashlib,sys,time,statistics
ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent
B=PARENT/'soma_ema_common_20261216'
P=PARENT/'soma_ema_p3_20261218'
AUD=PARENT/'soma_ema_p3_probe_audit_20261218'
REG=ROOT/'protocol'
REPORT=ROOT/'reports'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
csvread=lambda p:list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def save(p,r):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_suffix(p.suffix+'.tmp'+str(os.getpid()))
 tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf8')
 tmp.replace(p)
def write_csv(p,rows):
 if not rows:return
 tmp=p.with_suffix('.tmp'+str(os.getpid()))
 with tmp.open('w',encoding='utf-8-sig',newline='')as fp:
  w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
  w.writeheader();w.writerows(rows)
 tmp.replace(p)
def log(*args):print(time.strftime('%H:%M:%S'),*args,flush=True)
def evidence():
 dest=ROOT/'evidence';s=read(AUD/'inputs/status.json')
 assert s['final'] and s['full_heads_match']==s['restricted_heads_match']==1692
 for name in ['timing_summary','scoreboard','task_means','consistent_tasks','budget','stability','timing_pairs']:
  path=AUD/'reports'/(name+'.csv')
  (dest/path.name).write_bytes(path.read_bytes())
 def data(file):return csvread(dest/(file+'.csv'))
 p={'timing':data('timing_summary'),'ba':[v for v in data('scoreboard')if v['measure']=='BA'],
       'tasks':data('task_means'),'same':data('consistent_tasks'),'budget':data('budget'),'robust':data('stability'),'pairs':data('timing_pairs')}
 for g in p['timing']:
  rs=[r for r in p['pairs']if r['sample']==g['sample'] and g['dataset']in (r['dataset'],'all')]
  assert sum(int(i['earliest'])for i in rs)==int(g['earliest'])
  assert sum(int(i['earliest'])*int(i['BA_best']) for i in rs)==int(g['fast_and_BA'])
 save(dest/'prior.json',p)
 return p
def plan():
 return read(REG/'cohort.json')
spec=read(REG/'design.json')
arms=spec['policy']['arms']
grid=spec['grid']
def group_id(case):return case['source']+'_'+str(case['seed'])
def build(name):
 assert name in ['all','triad','recent']
 s='fresh'if name=='recent'else'used'
 seeds=list(range(48101,48113)) if s=='fresh'else list(range(26301,26304 if name=='triad'else 26313))
 ds=['controlled'] if s=='fresh'else ['controlled','cifar','dsprites','shapes3d']
 by={}
 for v in csvread(AUD/'inputs/records.csv'):
   if v['sample']!=s or int(v['seed'])not in seeds:continue
   by[(v['source'],int(v['seed']),v['method'])]=v
 groups={}
 for t in csvread(P/'reports/trajectories.csv'):
   f=t['source'];seed=int(t['seed']);a=t['method']
   if t['sample']!=s or seed not in seeds:continue
   assert t['rule']=='up100'and float(t['lambda_P3'])==spec['policy']['lambda']
   v=by[f,seed,a]
   assert all(v[k]==t[k] for k in ['model','method','N','dataset','extra_updates','accepted','probe_sha256'])
   c=groups.setdefault((f,seed),dict(source=f,dataset=v['dataset'],seed=seed,edges=[int(v['change2']),int(v['change3'])],
               role=v['role_hash'],arms={}))
   assert v['role_hash']==c['role'] and c['edges']==[int(v['change2']),int(v['change3'])]
   c['arms'][a]={k:t[k] for k in ['path','trajectory_sha256','probe_sha256','model','accepted','N','BA']}
 assert len(groups)==(len(ds)+1)*len(seeds)
 rank=['cifar','product_fourier','mixed_harmonics','dsprites','shapes3d']
 cases=[groups[i]for i in sorted(groups,key=lambda i:(i[1],rank.index(i[0])))]
 for c in cases:
  assert len(c['arms'])==3 and len({v['N'] for v in c['arms'].values()})==1
  assert c['edges'][1]-c['edges'][0]>max(grid) and c['edges'][1]+max(grid)<=3000
 header=dict(study=name,sample=s,seeds=seeds,datasets=ds,cases=cases,design=sha(REG/'design.json'),
  sourcefiles={str(k.relative_to(PARENT)):sha(k)for k in (P/'protocol/plan.json',P/'protocol/replication_lock.json',P/'reports/trajectories.csv',AUD/'inputs/records.csv',B/'configs/frozen.json')})
 if (REG/'cohort.json').exists():assert plan()==header
 else:save(REG/'cohort.json',header)
 print(name,ds,len(seeds),len(cases),'source-matched triplets')
if __name__=='__main__':
 evidence()
 if len(sys.argv)>1:build(sys.argv[1])
