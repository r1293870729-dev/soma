"""Historical controlled data and physically disjoint image roles, with causal arrivals."""
from common import *
from legacy_controlled import ControlledPhaseDataset,_make_orthogonal_embedding,PHASES
from image_assets import Images

DEFS={
 'controlled':[('S1_theta',0,0,8),('S2_theta',1,0,8),('S2_phi',1,1,8),('S3_theta',2,0,8),('S3_phi',2,1,8),('S3_branch',2,2,5)],
 'dsprites':[('S1_x',0,0,32),('S1_y',0,1,32),('S1_scale',0,2,6),('S1_orientation',0,4,2),('S2_shape',1,3,3),('S3_orientation',2,4,39)],
 'shapes3d':[('S1_floor_hue',0,0,10),('S1_wall_hue',0,1,10),('S1_object_hue',0,2,10),('S1_scale',0,3,8),('S1_orientation',0,5,2),('S2_shape',1,4,4),('S3_orientation',2,5,15)],
 'cifar':[('S1_class',0,0,10),('S2_class',1,0,10),('S3_class',2,0,10)]}
ROLES=['calibration','candidate-warm','candidate-eval','probe-train','probe-val','probe-test','train','validation']

class Data:
 def __init__(self,ds,seed,out):
  self.ds=ds;self.seed=seed;self.name=f'{ds}_seed{seed}';self.out=Path(out);self.cache={};self.probe_cache={};self.read_cache={};self.order_cache={};self.defs=DEFS[ds];self.asset=None
  if ds=='controlled':self.embedding=_make_orthogonal_embedding(64,8,seed+123)
  else:
   self.asset=Images(ds,dict(paths=C['image_paths']))
   if ds=='dsprites':
    self.asset.labels=self.asset.labels.copy();self.asset.labels[:,4]%=39
   self._allocate()
 def _allocate(self):
  path=ROOT/'data_cache'/f'{self.name}_roles.npy';meta=path.with_suffix('.json')
  if path.exists() and read(meta).get('role_schema')=='physical-circular-v2':self.codes=np.load(path,allow_pickle=False);self.partition=read(meta);return
  a=self.asset;unique,first,inverse=np.unique(a.ids,return_index=True,return_inverse=True);groups=[];seen=np.zeros(len(unique),bool)
  for pool in a.pools:
   ix=np.unique(inverse[pool]);new=ix[~seen[ix]];groups.append(new);seen[ix]=True
  fixed=C['role_counts']
  for attempt in range(1000):
   assignment=np.zeros(len(unique),np.uint8)
   for stage,group in enumerate(groups):
    if not len(group):continue
    if len(group)<sum(fixed.values())+128:raise RuntimeError('Not enough independent sources for roles')
    order=np.random.default_rng(seed_for('physical-role-partition',self.ds,self.seed,stage,attempt)).permutation(group);offset=0
    for role,n in fixed.items():assignment[order[offset:offset+n]]=ROLES.index(role)+1;offset+=n
    remain=order[offset:];n=int(len(remain)*.7);assignment[remain[:n]]=ROLES.index('train')+1;assignment[remain[n:]]=ROLES.index('validation')+1
   code=assignment[inverse];valid=True
   for _,stage,col,k in self.defs:
    pool=a.pools[stage]
    for role in ['probe-train','probe-val','probe-test']:
     ids=pool[code[pool]==ROLES.index(role)+1]
     _,ix=np.unique(a.ids[ids],return_index=True);ids=ids[ix]
     if set(np.unique(a.labels[ids,col]))!=set(range(k)):valid=False;break
    if not valid:break
   if valid:break
  else:raise RuntimeError('Class-complete independent image roles infeasible')
  if np.any(assignment==0):raise RuntimeError('Unregistered image identities')
  self.codes=assignment[inverse];np.save(path,self.codes);self.partition=dict(role_schema='physical-circular-v2',dataset=self.ds,seed=self.seed,source_ids_sha256=sha(a.cache/f'{self.ds}_hashes.npy'),roles={r:i+1 for i,r in enumerate(ROLES)},role_sha256=hashlib.sha256(self.codes.tobytes()).hexdigest(),physical_identity_cross_role_overlap=0,stage_counts=[{role:int(np.sum(self.codes[p]==i+1)) for i,role in enumerate(ROLES)} for p in a.pools],remaining_training_validation_ratio=[.7,.3],partition_support_attempt=attempt,allocation_uses_no_model_results=True,circular_endpoint_merge='dSprites orientation index39 (2pi) merged into index0 (0)' if self.ds=='dsprites' else None);save(meta,self.partition)
 @staticmethod
 def phase(t):return min((t-1)//1000,2)
 def pool(self,role,stage):
  key=role,stage
  if key in self.cache:return self.cache[key]
  if self.ds=='controlled':
   counts={'train':4096,'calibration':4096,'candidate-warm':1536,'candidate-eval':1536,'validation':2048,'probe-train':512,'probe-val':256,'probe-test':512};offsets={'train':0,'calibration':30000,'candidate-warm':100000,'candidate-eval':200000,'validation':400000,'probe-train':500000,'probe-val':600000,'probe-test':700000}
   d=ControlledPhaseDataset(PHASES[stage],self.embedding,counts[role],.02,self.seed+offsets[role]+stage*10000,32,.75,.5);raw=[d[i] for i in range(len(d))];x=torch.stack([r['image'].flatten() for r in raw]);v=torch.stack([r['factor_values'] for r in raw]);lab=torch.stack([(v[:,0]*8/(2*math.pi)).floor().long().clamp(0,7),(v[:,1]*8/(2*math.pi)).floor().long().clamp(0,7),v[:,2].long()],1).numpy();p=dict(ids=np.arange(len(x)),x=x,labels=lab)
  else:
   ids=self.asset.pools[stage];ids=ids[self.codes[ids]==ROLES.index(role)+1];_,ix=np.unique(self.asset.ids[ids],return_index=True);ids=ids[ix]
   if not len(ids):raise RuntimeError('Empty physical role pool')
   if role=='train' and len(ids)>4096:ids=np.random.default_rng(seed_for('train-pool',self.ds,self.seed,stage)).choice(ids,4096,replace=False)
   p=dict(ids=ids,labels=self.asset.labels[ids])
  self.cache[key]=p;return p
 def read_pool(self,role,stage,ix,arrived):
  if stage>arrived:raise RuntimeError('Future image read')
  p=self.pool(role,stage)
  if self.ds=='controlled':return p['x'][np.asarray(ix)]
  return self.asset.read(stage,p['ids'][np.asarray(ix)],arrived)
 def physical_ids(self,role,stage,ix):
  p=self.pool(role,stage)
  if self.ds=='controlled':return [f'controlled:{self.seed}:{role}:{stage}:{int(i)}' for i in np.asarray(ix)]
  return [self.ds+':'+a.tobytes().hex() for a in self.asset.ids[p['ids'][np.asarray(ix)]]]
 def online(self,t):
  stage=self.phase(t);p=self.pool('train',stage);key=('order',stage)
  if key not in self.order_cache:
   need=1000*C['batch'];rng=np.random.default_rng(seed_for('online-order',self.ds,self.seed,stage));self.order_cache[key]=np.concatenate([rng.permutation(len(p['ids'])) for _ in range(math.ceil(need/len(p['ids'])))])[:need]
  i=(t-1)%1000*C['batch'];ix=self.order_cache[key][i:i+C['batch']];return self.read_pool('train',stage,ix,stage),digest(ix.tolist())
 def calibration(self,i):
  n=len(self.pool('calibration',0)['ids']);ix=np.random.default_rng(seed_for('cal-order',self.ds,self.seed,i)).integers(0,n,C['batch']);return self.read_pool('calibration',0,ix,0)
 def bank(self,t):
  end=t//10;start=max(1,end-math.ceil(C['editor']['bank_rows']/C['batch'])+1);out={}
  if end<1:raise RuntimeError('No arrived candidate rows')
  for role in ['candidate-warm','candidate-eval']:
   chunks=[];ids=[];arrivals=[]
   for j in range(start,end+1):
    when=j*10;stage=self.phase(when);p=self.pool(role,stage);ix=np.random.default_rng(seed_for('candidate-arrival',self.ds,self.seed,role,j)).integers(0,len(p['ids']),C['batch']);chunks.append(self.read_pool(role,stage,ix,self.phase(t)));ids+=self.physical_ids(role,stage,ix);arrivals += [when]*C['batch']
   x=torch.cat(chunks);perm=np.random.default_rng(seed_for('whole-bank-permutation',self.ds,self.seed,role,t)).permutation(len(x));out[role]=dict(x=x[perm],ids=[ids[i] for i in perm],arrivals=[arrivals[i] for i in perm])
  if set(out['candidate-warm']['ids'])&set(out['candidate-eval']['ids']):raise RuntimeError('Warm/eval physical overlap')
  if any(max(v['arrivals'])>t for v in out.values()):raise RuntimeError('Future candidate row')
  return out
 def probe_data(self,stage):
  if stage in self.probe_cache:return self.probe_cache[stage]
  required=[(col,k) for _,s,col,k in self.defs if s==stage];out={}
  for role,n in [('probe-train',512),('probe-val',256),('probe-test',512)]:
   p=self.pool(role,stage)
   rng=np.random.default_rng(seed_for('probe-support-only',self.ds,self.seed,role,stage));reserved=set()
   for col,k in required:
    for cls in range(k):
     candidates=np.flatnonzero(p['labels'][:,col]==cls)
     if not len(candidates):raise RuntimeError('Insufficient physical probe class support')
     reserved.add(int(rng.choice(candidates)))
   if len(reserved)>n:raise RuntimeError('Probe support quota exceeds sample budget')
   rest=np.setdiff1d(np.arange(len(p['ids'])),np.array(sorted(reserved)),assume_unique=True);extra=rng.choice(rest,min(n,len(p['ids']))-len(reserved),replace=False);ix=rng.permutation(np.r_[sorted(reserved),extra]).astype(np.int64)
   out[role]=dict(x=self.read_pool(role,stage,ix,stage),labels=p['labels'][ix],ids=self.physical_ids(role,stage,ix))
  sets=[set(v['ids']) for v in out.values()]
  if any(sets[i]&sets[j] for i in range(3) for j in range(i)):raise RuntimeError('Probe role overlap')
  self.probe_cache[stage]=out;return out
 def validation(self,stage):
  key=('validation',stage)
  if key not in self.read_cache:
   p=self.pool('validation',stage);ix=np.random.default_rng(seed_for('validation',self.ds,self.seed,stage)).choice(len(p['ids']),min(64,len(p['ids'])),replace=False);self.read_cache[key]=self.read_pool('validation',stage,ix,stage)
  return self.read_cache[key]
 def manifest(self):
  return dict(dataset=self.ds,seed=self.seed,roles=self.partition if self.asset is not None else 'independent role-specific historical generator seeds',stage_rows=[len(p) for p in self.asset.pools] if self.asset is not None else [4096]*3,tasks=[dict(name=n,phase=s+1,column=c,classes=k,arrival=s*1000+1) for n,s,c,k in self.defs],no_future_candidate_data=True,probe_labels_not_in_trigger=True,image_model_extension=self.ds!='controlled',CIFAR_stages='clean train -> motion_blur severity3(test identities) -> frost severity3(same test identities)' if self.ds=='cifar' else None)
