"""Matched shifted streams. Generator lookup is confined to the data source."""
from pilot import *
from editor import construct
from common import clean
from source.generator import Generator
from functools import lru_cache
P=read(root/'configs/plan.json')
OUT=root/'results';STA=root/'cache'
SEEDS=P['seeds']
FAMILIES=['product_fourier','mixed_harmonics','cifar','dsprites','shapes3d']
ROLES=['probe-train','probe-val','probe-test']
VARIABLES=[('S1_theta',0,0,8),('S2_theta',1,0,8),('S2_phi',1,1,8),('S3_theta',2,0,8),('S3_phi',2,1,8),('S3_branch',2,2,4)]
def cases(which):
 for s in SEEDS:
  for width in P['dc']:
   for fam in FAMILIES:
    if which in ['all',fam] or (which=='controlled'and fam!='cifar'):yield fam,s,width
def directory(fam,s,width):
 f=OUT/f'{fam}_{s}_d{width}'
 f.mkdir(parents=True,exist_ok=True)
 return f
@lru_cache(maxsize=2)
def generator(f):
 base=read(root/'source/base.json')['generator']
 return Generator(f,dict(base,strength=read(root/'source'/f'{f}.json')['strength']))
class Stream:
 def __init__(self,fam,s,width):
  self.fam=fam;self.seed=s;self.w=width
  self.ds=fam if fam in ('cifar','dsprites','shapes3d') else 'controlled'
  self.name=f'{fam}_seed{s}'
  self.edges=P['layouts'][str(s)]
  self.ends=[e-1 for e in self.edges]+[3000]
  self.p=directory(fam,s,width)
  self.cache=STA/self.p.name;self.cache.mkdir(parents=True,exist_ok=True)
  self.order={};self.train={};self.mem={}
  if self.ds!='controlled':
   self.a=Data(fam,s,self.p);self.defs=self.a.defs
   assert self.a.partition['role_sha256']==hashlib.sha256(self.a.codes.tobytes()).hexdigest()
   assert sha(self.a.asset.cache/f'{fam}_hashes.npy')==self.a.partition['source_ids_sha256']
   self.a.asset.load()
   ids=self.a.asset.ids;ix=np.argsort(ids);mask=ids[ix[1:]]==ids[ix[:-1]]
   assert not np.any(self.a.codes[ix[1:]][mask]!=self.a.codes[ix[:-1]][mask])
   info=self.a.manifest()
   for entry in info['tasks']:entry['arrival']=([1]+self.edges)[entry['phase']-1]
  else:
   self.gen=generator(fam);self.defs=VARIABLES
   info=dict(renderer=fam,seed=s,embedding=self.gen.metadata['embedding_sha256'],
     strength=self.gen.plan['strength'],tasks=self.defs,independent_role_seeds=True)
  self.data=dict(fam=fam,seed=s,split=info,edges=self.edges)
 def phase(self,t):
  return int(t>=self.edges[0])+int(t>=self.edges[1])
 def online(self,t):
  j=self.phase(t)
  if self.ds=='controlled':
   a=self.gen.role(self.seed,'online:'+str(t),j,128)
   return torch.from_numpy(a['x']),a['observation_sha256']
  if j not in self.order:
   a=self.a;p=a.pool('train',j);n=len(p['ids'])
   self.train[j]=a.read_pool('train',j,np.arange(n),j)
   need=128*(self.ends[j]-(self.ends[j-1]if j else 0))
   rng=np.random.default_rng(seed_for('online-order',self.ds,self.seed,j))
   self.order[j]=np.concatenate([rng.permutation(n)for _ in range(math.ceil(need/n))]).reshape(-1)[:need].reshape(-1,128)
  ix=self.order[j][t-1-(self.ends[j-1]if j else 0)]
  x=self.train[j][ix];ids=self.a.pool('train',j)['ids'][ix]
  return x,hashlib.sha256(np.int64(j).tobytes()+ids.tobytes()).hexdigest()
 def bank(self,t):
  out={}
  assert t%10==0 and t>=40
  for role in ['candidate-warm','candidate-eval']:
   chunks=[];ids=[];times=[]
   for at in range(t-30,t+1,10):
    j=self.phase(at);times.extend([at]*128)
    if self.ds=='controlled':
     z=self.gen.role(self.seed,'bank:'+role+':'+str(at),j,128)
     chunks.append(torch.from_numpy(z['x']));ids.extend(z['ids'])
    else:
     a=self.a;n=len(a.pool(role,j)['ids'])
     ix=np.random.default_rng(seed_for('candidate-arrival',self.ds,self.seed,role,at//10)).integers(0,n,128)
     chunks.append(a.read_pool(role,j,ix,self.phase(t)));ids.extend(a.physical_ids(role,j,ix))
   perm=np.random.default_rng(seed_for('whole-bank-permutation',self.ds,self.seed,role,t)).permutation(512)
   out[role]=dict(x=torch.cat(chunks)[perm],ids=[ids[i]for i in perm],arrivals=[times[i]for i in perm])
  assert not set(out['candidate-warm']['ids'])&set(out['candidate-eval']['ids'])
  return out
 def probe(self,j):
  if self.ds!='controlled':return self.a.probe_data(j)
  out={}
  for role,n in C['probe_roles'].items():
   z=self.gen.role(self.seed,'heldout:'+role+(':local'if j==3 else ''),min(j,2),n,branch_only=j==3)
   y=z['labels'].copy()
   if j==3:y[:,2]-=1
   out[role]=dict(x=torch.from_numpy(z['x']),labels=y,ids=z['ids'])
  return out
 def valid(self,j):
  if self.ds!='controlled':return self.a.validation(j)
  return torch.from_numpy(self.gen.role(self.seed,'validation',j,512)['x'])
def init(d):
 m=initialize(d.ds,d.seed);o=Adam(m)
 with torch.no_grad():
  for i in range(1,d.w):m,o,_=construct(m,o,dict(op='grow',new_B_column=torch.zeros(1)),d.name,-i)
 return m,o
def step(d,tr,obs,t):
 x,order=d.online(t)
 v=tr.update(x.to(DEVICE),d.name,t)
 r=obs.update(tr.residual.cpu())
 loss,rms,mse,kl,aux=values(v)
 return dict(t=t,order=order,loss=loss,rms=rms,mse=mse,kl=kl,aux=aux,R=r['ema_R'],dc=len(tr.m.cids))
def make_obs(d):return Observer(Projection(d.ds,d.seed))
