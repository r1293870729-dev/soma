from pathlib import Path
import sys,time
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'core'))
from design import *
from data import Data
from observer import Observer,Projection
if __name__=='__main__':
 print('env',DEVICE,torch.backends.mps.is_available(),torch.__version__)
 for ds in ['dsprites','shapes3d']:
  s=8000
  d=Data(ds,s,root/'cache')
  x=d.online(1)[0]
  print(ds,x.shape,x.min(),x.max(),d.manifest()['stage_rows'])
  m=initialize(ds,s);tr=Train(m,Adam(m));ob=Observer(Projection(ds,s))
  for batch in [128,64]:
   for t in range(1,34):
    if t==4:stamp=time.time()
    x=d.online(t)[0][:batch].to(DEVICE)
    v=ob.update(tr.resid(x[:64]).cpu())
    val=values(tr.update(x,d.name,t))
   print(ds,batch,(time.time()-stamp)/30,v,val)
