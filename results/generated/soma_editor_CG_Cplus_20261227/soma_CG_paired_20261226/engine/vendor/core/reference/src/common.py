from pathlib import Path
import os,sys,json,csv,hashlib,math,time,copy
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];C=json.loads((ROOT/'configs/run.json').read_text());sys.path[:0]=[str(ROOT/'vendor'),str(ROOT/'vendor/native')]
def seed_for(*a):return int.from_bytes(hashlib.sha256(json.dumps(a,separators=(',',':')).encode()).digest()[:8],'little')%(2**63-1)
def clean(v):
 if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
 if isinstance(v,(list,tuple)):return [clean(x) for x in v]
 if isinstance(v,np.ndarray):return clean(v.tolist())
 if isinstance(v,(np.bool_,bool)):return bool(v)
 if isinstance(v,(np.integer,int)):return int(v)
 if isinstance(v,(np.floating,float)):return float(v) if math.isfinite(v) else None
 return v
def save(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.partial');t.write_text(json.dumps(clean(d),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');t.replace(p)
def read(p):
 try:return json.loads(Path(p).read_text())
 except (OSError,json.JSONDecodeError):return {}
def append(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);new=not p.exists()
 with p.open('a',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(d));w.writeheader() if new else None;w.writerow(d)
def rows(p):
 if not Path(p).exists():return []
 with Path(p).open() as f:return list(csv.DictReader(f))
def checkpoint(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.partial');torch.save(d,t);t.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def frozen():
 if sha(ROOT/'configs/run.json')!=(ROOT/'configs/run.sha256').read_text().strip():raise RuntimeError('Frozen config changed')
 pins=read(ROOT/'provenance/execution_pins.json')
 for name,value in pins.get('files',{}).items():
  if sha(ROOT/name)!=value:raise RuntimeError('Pinned source changed: '+name)
def digest(v):
 h=hashlib.sha256()
 def walk(a):
  if torch.is_tensor(a):h.update(str((a.dtype,tuple(a.shape))).encode());h.update(a.detach().cpu().contiguous().numpy().tobytes())
  elif isinstance(a,dict):
   for k in sorted(a,key=str):h.update(str(k).encode());walk(a[k])
  elif isinstance(a,(list,tuple)):
   for x in a:walk(x)
  else:h.update(repr(a).encode())
 walk(v);return h.hexdigest()
def progress(ds,seed,method,phase,t=0,end=3000,**extra):save(ROOT/'reports/live.json',dict(dataset=ds,seed=seed,method=method,phase=phase,step=t,end=end,updated_at=time.time(),**extra))
def pairs():return [dict(dataset=ds,seed=s,name=f'{ds}_seed{s}') for s in C['seeds'] for ds in C['datasets']]
