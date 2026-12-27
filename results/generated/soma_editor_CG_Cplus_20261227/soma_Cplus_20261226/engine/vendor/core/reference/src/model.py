"""Explicit editable MLP/CNN SOMA adapter, with coordinate-age Adam inheritance."""
from common import *
from torch import nn
import torch.nn.functional as F
from soma.runtime.losses import kl_to_structured_prior,posterior_block_regularization

class SOMA(nn.Module):
 def __init__(self,ds,cids=None,nids=None,A=None,family="linear"):
  super().__init__();self.ds=ds;self.cids=[0] if cids is None else list(cids);self.nids=[0] if nids is None else list(nids);d=len(self.cids);k=len(self.nids);p=C['datasets'][ds];self.next_cid=max(self.cids)+1;self.next_nid=max(self.nids)+1
  if ds=='controlled':
   self.encoder=nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU());h=128;self.feature_shape=None
   self.input_proj=nn.Linear(3*d+4,128);self.decoder=nn.Sequential(nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,64))
  else:
   ch=p['channels'];blocks=[];inch=p['shape'][0]
   for outch in ch:blocks += [nn.Conv2d(inch,outch,4,2,1),nn.GELU()];inch=outch
   self.encoder=nn.Sequential(*blocks);self.feature_shape=(ch[-1],p['shape'][1]//2**len(ch),p['shape'][2]//2**len(ch));h=math.prod(self.feature_shape);self.input_proj=nn.Linear(3*d+4,h);blocks=[];rev=list(reversed(ch))
   for i,inch in enumerate(rev):
    blocks.append(nn.ConvTranspose2d(inch,p['shape'][0] if i==len(rev)-1 else rev[i+1],4,2,1))
    if i!=len(rev)-1:blocks.append(nn.GELU())
   self.decoder=nn.Sequential(*blocks)
  self.mu_c=nn.Linear(h,d);self.lv_c=nn.Linear(h,d);self.mu_r=nn.Linear(h,4);self.lv_r=nn.Linear(h,4);self.B=nn.Parameter(torch.zeros(k,d));self.register_buffer('A',torch.zeros(k,k) if A is None else A.clone())
  self.family=family
  if family not in ("linear","attention","mlp"):raise ValueError(family)
  self.paths=("ws","wc","wq","wk","wv") if family!="linear" else ()
  for name in self.paths:
   self.register_parameter(name,nn.Parameter(nn.init.xavier_uniform_(torch.empty(d,d))))
 def encode(self,x):
  z=self.encoder(x).flatten(1)
  if getattr(self,'symmetric_grow',False):
   # Keep the original five readouts on x. Average only for the newly added c.
   assert len(self.cids)==2 and len(self.nids)==1 and self.ds in ('cifar','shapes3d','controlled')
   avg=(z+self.encoder(x.flip(-1)).flatten(1))*.5
   def means(layer):return torch.cat((layer(z)[:,:1],layer(avg)[:,1:]),1)
   return means(self.mu_c),means(self.lv_c).clamp(-12,12),self.mu_r(z),self.lv_r(z).clamp(-12,12)
  return self.mu_c(z),self.lv_c(z).clamp(-12,12),self.mu_r(z),self.lv_r(z).clamp(-12,12)
 def responsibilities(self,c):return torch.softmax(-(c[:,None,:]-(self.B-self.B.mean(0))[None,:,:]).square().sum(-1)/(2*C['model']['sigma_node']**2),1)
 def readouts(self,c,r,w,b,A,keep=None):
  self_info=w@b
  if self.family=="linear":
   a=A+torch.eye(len(A),device=c.device)
   inv=a.sum(1).clamp_min(1e-8).rsqrt()
   y=w@((inv[:,None]*a*inv[None,:])@b)
  else:
   ws,wc,wq,wk,wv=[getattr(self,k) for k in self.paths]
   if keep is not None:
    ws,wc,wq,wk,wv=[p[keep][:,keep] for p in (ws,wc,wq,wk,wv)]
   if self.family=="attention":
    # One head. Reference dimension 4 and node scale stay fixed across Grow.
    q=(c[:,None,:]+b[None,:,:])@wq
    score=(q@(b@wk).T)/(2*C['model']['sigma_node']**2)
    allowed=A+torch.eye(len(A),device=A.device)
    attn=torch.softmax(score.masked_fill(allowed[None,:,:]==0,-1.e9),dim=-1)
    h=F.gelu((b@ws)[None,:,:]+(c@wc)[:,None,:]+attn@(b@wv))
    y=(w[:,:,None]*h).sum(1)
   else:
    # Equal number of trainable matrices. No access to adjacency.
    y=F.gelu(self_info@ws + c@wc + F.gelu(self_info@wq+c@wk)@wv)
  return torch.cat((c,r,self_info,y),1)
 def decode(self,c,r):
  b=self.B-self.B.mean(0);w=self.responsibilities(c)
  z=self.input_proj(self.readouts(c,r,w,b,self.A))
  if self.feature_shape is not None:z=z.view(len(c),*self.feature_shape)
  raw=self.decoder(z);return raw if self.ds=='controlled' else raw.sigmoid(),raw
 def forward(self,x,eps):
  mc,lc,mr,lr=self.encode(x);c=mc+(.5*lc).exp()*eps[:,:len(self.cids)];r=mr+(.5*lr).exp()*eps[:,len(self.cids):];hat,raw=self.decode(c,r);return hat,raw,(mc,lc,mr,lr,c,self.responsibilities(c))
 def labels(self):
  out={n:[list(range(s)) for s in p.shape] for n,p in self.named_parameters()}
  for n in ['mu_c.weight','mu_c.bias','lv_c.weight','lv_c.bias']:out[n][0]=list(self.cids)
  for k in self.paths:out[k]=[list(self.cids),list(self.cids)]
  out['B']=[list(self.nids),list(self.cids)];out['input_proj.weight'][1]=['c:'+str(i) for i in self.cids]+['r:'+str(i) for i in range(4)]+['s0:'+str(i) for i in self.cids]+['s1:'+str(i) for i in self.cids];return out
 def project(self):
  with torch.no_grad():self.B.sub_(self.B.mean(0));self.B.mul_(min(1.,10*math.sqrt(len(self.nids))/max(float(self.B.norm()),1e-30)))
 def pack(self):
  p=dict(family=self.family,dataset=self.ds,cids=self.cids,nids=self.nids,next_cid=self.next_cid,next_nid=self.next_nid,model=self.state_dict())
  if getattr(self,'symmetric_grow',False):p['symmetric_grow']=True
  return p
 @classmethod
 def unpack(cls,p):
  with torch.random.fork_rng(devices=[]):m=cls(p['dataset'],p['cids'].copy(),p['nids'].copy(),family=p.get('family','linear'))
  m.symmetric_grow=p.get('symmetric_grow',False);m.load_state_dict(p['model']);m.next_cid=p['next_cid'];m.next_nid=p['next_nid'];return m

def initialize(ds,seed):
 with torch.random.fork_rng(devices=[]):torch.manual_seed(seed);return SOMA(ds)
def noise(m,pair,role,t,n):
 tags=['c:'+str(i) for i in m.cids]+['r:'+str(i) for i in range(4)]
 return torch.stack([torch.randn(n,generator=torch.Generator().manual_seed(seed_for('online-soma-noise',pair,role,t,k))) for k in tags],1)
def complexity(m):return len(m.nids)+.25*float(torch.triu(m.A>.05,1).sum())+len(m.cids)
def regularize(mc,mr,w,history=None):
 # Complete posterior-mean raw moments. Stop the past but keep the new sample differentiable.
 z=torch.cat([mc,mr],1)
 mu=z.mean(0);second=(z.T@z)/len(z);r=w.mean(0)
 if history is not None:
  a=C['model']['alpha_online']
  if 'mu' in history:
   mu=torch.lerp(history['mu'],mu,a);second=torch.lerp(history['second'],second,a);r=torch.lerp(history['usage'],r,a)
  history.update(mu=mu.detach(),second=second.detach(),usage=r.detach())
 cov=second-mu[:,None]*mu[None,:]
 d=mc.shape[1];vx=cov[:d,:d].diagonal().sum().clamp_min(0);vy=cov[d:,d:].diagonal().sum().clamp_min(0)
 sep=cov[:d,d:].square().sum()/((vx+1e-6)*(vy+1e-6))
 target=C['model']['rho']/len(r)
 return sep,(torch.relu(target-r)/target).square().mean()
def objective(m,x,eps,history=None):
 hat,raw,v=m(x,eps);mc,lc,mr,lr,c,w=v;p=C['model']
 # One common Gaussian likelihood for all four datasets.
 rec=(.5*(hat-x).square()/p['sigma']**2+math.log(p['sigma']*math.sqrt(2*math.pi))).flatten(1).sum(1).mean()
 kl=kl_to_structured_prior(c,mc,lc,mr,lr,m.B,p['sigma_node'],1.);sep,use=regularize(mc,mr,w,history);fit=rec+p['beta_kl']*kl;aux=p['sep']*sep+p['use']*use;total=fit+aux
 # Caller checks stacked losses and gradients.
 return total,dict(rec=rec,kl=kl,sep=sep,use=use,fit=fit,aux=aux,mse=(hat-x).square().mean()),hat

class Adam:
 def __init__(self,m):self.s={n:dict(m=torch.zeros_like(p),v=torch.zeros_like(p),age=torch.zeros_like(p,dtype=torch.int64)) for n,p in m.named_parameters()};self.updates=0;self.history={}
 def step(self,m):
  c=C['optimizer']
  with torch.no_grad():
   for n,p in m.named_parameters():
    if p.grad is None:continue
    g=p.grad
    if not torch.isfinite(g).all():raise FloatingPointError('Nonfinite optimizer gradient')
    s=self.s[n];s['age']+=1;s['m'].mul_(c['beta1']).add_(g,alpha=1-c['beta1']);s['v'].mul_(c['beta2']).addcmul_(g,g,value=1-c['beta2']);p.add_(-c['lr']*(s['m']/(1-c['beta1']**s['age']))/((s['v']/(1-c['beta2']**s['age'])).sqrt()+c['epsilon']))
  self.updates+=1;m.project()
 def pack(self):return dict(slots=self.s,updates=self.updates,history=self.history)
 @classmethod
 def unpack(cls,m,p):o=cls(m);o.s=copy.deepcopy(p['slots']);o.updates=p['updates'];o.history=copy.deepcopy(p['history']);return o
def step(m,o,x,pair,role,t,force=False):
 m.zero_grad(set_to_none=True);loss,parts,hat=objective(m,x,noise(m,pair,role,t,len(x)),o.history);loss.backward();g2=sum(float(p.grad.square().sum()) for p in m.parameters() if p.grad is not None);g=math.sqrt(g2)
 if not math.isfinite(g):raise FloatingPointError('Nonfinite gradient norm')
 updated=True
 if updated:o.step(m)
 return {k:float(v.detach()) for k,v in parts.items()},hat.detach(),g,g/math.sqrt(sum(p.numel() for p in m.parameters())),updated

def transfer(parent,child,opt):
 old=dict(parent.named_parameters());before=parent.labels();after=child.labels();out=Adam(child);mapping={}
 with torch.no_grad():
  for key,p in child.named_parameters():
   src=old[key]
   if before[key]==after[key]:
    if p.shape!=src.shape:raise RuntimeError('Equal semantics, unequal tensor shape')
    p.copy_(src)
    for f in ['m','v','age']:out.s[key][f].copy_(opt.s[key][f])
    count=p.numel()
   else:
    if p.ndim>2:raise RuntimeError('Unregistered changed convolution semantics')
    pairs=[]
    for a,b in zip(before[key],after[key]):
     ix={v:i for i,v in enumerate(a)};pairs.append([(ix[v],j) for j,v in enumerate(b) if v in ix])
    if p.ndim==1:
     oi=torch.tensor([a for a,b in pairs[0]],dtype=torch.long);nj=torch.tensor([b for a,b in pairs[0]],dtype=torch.long);p[nj]=src[oi]
     for f in ['m','v','age']:out.s[key][f][nj]=opt.s[key][f][oi]
     count=len(oi)
    else:
     oi=torch.tensor([a for a,b in pairs[0]],dtype=torch.long);nj=torch.tensor([b for a,b in pairs[0]],dtype=torch.long);oj=torch.tensor([a for a,b in pairs[1]],dtype=torch.long);nk=torch.tensor([b for a,b in pairs[1]],dtype=torch.long);p[nj[:,None],nk[None,:]]=src[oi[:,None],oj[None,:]]
     for f in ['m','v','age']:out.s[key][f][nj[:,None],nk[None,:]]=opt.s[key][f][oi[:,None],oj[None,:]]
     count=len(oi)*len(oj)
   mapping[key]=dict(old_shape=list(src.shape),new_shape=list(p.shape),inherited=count,new=p.numel()-count)
 out.updates=opt.updates;child.next_cid=parent.next_cid;child.next_nid=parent.next_nid;return out,mapping
