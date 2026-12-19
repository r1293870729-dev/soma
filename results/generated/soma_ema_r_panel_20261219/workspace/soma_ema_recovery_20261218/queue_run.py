"""Serial MPS replay, CPU replay and CPU offline scoring. All stages resume from atomic files."""
from runtime import *
from concurrent.futures import ThreadPoolExecutor
import subprocess,traceback
lock=register()
mode=sys.argv[1]
folder=ROOT/'logs'
def invoke(c,stage):
 key=group_id(c);status=ROOT/('raw' if stage=='replay'else 'score')/key/'done.json'
 if ready(status,lock):return
 device='mps' if stage=='replay'and c['dataset']!='controlled'else'cpu'
 with (folder/(stage+'_'+key+'.log')).open('a')as fh:
  log('START',stage,device,key)
  subprocess.run([sys.executable,'-u','-B',stage+'.py',key],cwd=ROOT,env=dict(os.environ,SOMA_DEVICE=device,KMP_USE_SHM='0'),stdout=fh,stderr=fh,check=True)
 assert ready(status,lock)
 log('DONE',stage,device,key)
def controlled(c):
 invoke(c,'replay')
 invoke(c,'measure')
def follow(c):
 dest=ROOT/'raw'/group_id(c)/'done.json'
 end=time.monotonic()+4*3600
 while not ready(dest,lock):
  if time.monotonic()>end:raise TimeoutError(group_id(c))
  time.sleep(15)
 invoke(c,'measure')
if mode=='mps':
 for case in cases('mps'):invoke(case,'replay')
elif mode=='cpu':
 with ThreadPoolExecutor(max_workers=3)as pool:
  list(pool.map(controlled,cases('cpu')))
elif mode=='images':
 for case in cases('mps'):follow(case)
else:raise ValueError(mode)
log('COMPLETE',mode)
