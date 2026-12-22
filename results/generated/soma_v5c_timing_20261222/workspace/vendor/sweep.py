"""Dataset-wise early disqualification on development. One irrevocable test choice."""
import json,hashlib,os,sys,time,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_text())
def write(f,obj):
 t=f.with_suffix('.partial');t.write_text(json.dumps(obj,indent=2));t.replace(f)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=read(root/'configs/plan.json');D=root/'results'
domains=['controlled','cifar','dsprites','shapes3d']
def run(stage,pack,ds,arms):
 file=D/stage/pack/ds/'metrics.json'
 if not file.exists():
  dev='cpu' if ds=='controlled' else 'mps'
  subprocess.run([sys.executable,'-B','-u',str(root/'unified.py'),stage,pack,ds,','.join(arms)],env=dict(os.environ,SOMA_DEVICE=dev),cwd=root,check=True)
 z=read(file);assert z['lock']==sha(root/'configs/frozen.json')
 assert set(z['data'])==set(arms+['periodic','random'])
 return z['data']
def search():
 locked=D/'choice.json'
 if not locked.exists():
  records=[]
  for pack in P['packs']:
   live=list(P['rules']);floors={a:100.0 for a in live}
   for ds in domains:
    z=run('dev',pack,ds,live)
    for a in live:floors[a]=min(floors[a],z[a]['margin'])
    records.append(dict(pack=pack,dataset=ds,margins={a:z[a]['margin']for a in live}))
    write(D/'screen.json',records)
    live=[a for a in live if floors[a]>0]
    print('screen',pack,ds,'remaining',len(live),flush=True)
    if not live:break
   if live:
    winner=max(live,key=lambda x:floors[x])
    write(locked,dict(at=time.time(),seal=sha(root/'configs/frozen.json'),screen=sha(D/'screen.json'),pack=pack,rule=winner,smallest=floors[winner],n_screened=len(P['rules'])*(list(P['packs']).index(pack)+1)))
    break
  if not locked.exists():print('NO DEVELOPMENT PASS',flush=True);return
 choice=read(locked)
 assert choice['screen']==sha(D/'screen.json') and choice['seal']==sha(root/'configs/frozen.json')
 print('HOLDOUT START',choice,flush=True)
 for ds in domains:run('check',choice['pack'],ds,[choice['rule']])
 print('HOLDOUT DONE',flush=True)
if __name__=='__main__':search()

