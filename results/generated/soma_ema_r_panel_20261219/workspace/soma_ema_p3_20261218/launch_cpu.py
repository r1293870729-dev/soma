"""Limited concurrency on CPU, one process at a time on MPS."""
import os,sys,subprocess,concurrent.futures as cf
from pathlib import Path
from engine import PLAN,WORK,OUT,check_headers,signature,load
def worker(case):
 f,s,rules=case
 if all((OUT/f'{f}_{s}'/(m+'.json')).exists() and load(OUT/f'{f}_{s}'/(m+'.json')).get('stamp')==signature() for m in rules):return
 dest=WORK/'logs'/f'cpu_{f}_{s}.log'
 with dest.open('a') as fp:
  ret=subprocess.run([sys.executable,'-B','-u','engine.py',f,str(s),*rules],cwd=WORK,stdout=fp,stderr=fp,env=dict(os.environ,SOMA_DEVICE='cpu',KMP_USE_SHM='0'))
  if ret.returncode:raise RuntimeError(str(case))
if __name__=='__main__':
 check_headers()
 todo=[(f,s,sys.argv[1:]) for s in (9003,9001,9002) for f in PLAN['controlled'] if not(os.getenv('OMIT')==f+str(s))]
 with cf.ThreadPoolExecutor(max_workers=4)as ex:list(ex.map(worker,todo))
