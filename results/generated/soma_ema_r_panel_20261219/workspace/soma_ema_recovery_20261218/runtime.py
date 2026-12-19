from assets import *
import tempfile,shutil,collections,gc
def register(create=False):
 files=[REG/'design.json',REG/'cohort.json',*[ROOT/f for f in ['assets.py','runtime.py','replay.py','measure.py']]]
 hashes={str(f.relative_to(ROOT)):sha(f)for f in files}
 path=REG/'lock.json'
 if create and not path.exists():save(path,hashes)
 assert read(path)==hashes
 cfg=plan()
 for file,h in cfg['sourcefiles'].items():assert sha(PARENT/file)==h,file
 sys.path.insert(0,str(P))
 import engine as e
 e.check_headers()
 assert cfg['design']==sha(REG/'design.json') and e.H==spec['policy']['H']
 return sha(path)
def prepare(case,tmp):
 sys.path.insert(0,str(B))
 import streams as st,data,design,common
 from model import SOMA
 f=case['source'];seed=case['seed']
 data.ROOT=tmp;st.OUT=tmp/'runs';st.STA=tmp/'cache'
 st.P['layouts'].update(read(P/'protocol/replication_lock.json')['layouts'])
 if case['dataset']!='controlled':
  (tmp/'data_cache').mkdir(exist_ok=True)
  for ext in ['.npy','.json']:
   name=f+'_seed'+str(seed)+'_roles'+ext
   shutil.copyfile(B/'core/reference/data_cache'/name,tmp/'data_cache'/name)
 d=st.Stream(f,seed,4)
 assert d.edges==case['edges'] and d.ds==case['dataset']
 if d.ds!='controlled':assert d.a.partition['physical_identity_cross_role_overlap']==0
 return d
def checkpoint_load(path):
 import torch
 return torch.load(path,map_location='cpu',weights_only=True)
def cases(device):
 return [q for q in plan()['cases']if (q['dataset']=='controlled')==(device=='cpu')]
def ready(file,lock):
 if not file.is_file():return False
 assert read(file)['lock']==lock
 return True
if __name__=='__main__':print(register(True))
