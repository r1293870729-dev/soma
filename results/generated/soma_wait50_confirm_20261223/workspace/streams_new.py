from clocks import ROOT,edges,schedule,online,G
import common4 as c
import math,hashlib,os,sys,time,copy,json
import numpy as np
import torch
P=c.read(ROOT/'plan.json')
class Stream(c.Source):
    def __init__(self,f,s):
        super().__init__(f,s)
        self.edges=edges(s)
        self.folder=ROOT/'runs'/self.name
        self.case='abrupt'
        self.cfg=G.get('prior/thresholds_'+f+'.json')
        self.noise_axis=None
        assert self.kind=='test' and self.w==4 and c.C['model']['beta_kl']==1
    def phase(self,t):
        if self.case in ('stable','noise'):return 0
        if self.case=='one':return int(t>=self.edges[0])
        return super().phase(t)
    def base(self,r,t,n,j):
        if self.ds=='controlled':
            role='online:'+str(t) if r=='online' else 'q2-'+r+':'+str(t)
            a=self.gen.role(self.seed,role,j,n)
            return torch.from_numpy(a['x']),a['observation_sha256'] if r=='online' else list(a['ids'])
        if r=='online':
            role=self.kind+'_train'
            if j not in self.xpool:
                ids=self.pool(role,j);N=len(ids);self.xpool[j]=self.a.read(j,ids,j)
                rng=np.random.default_rng(c.seed_for('ordered-epoch',self.name,j))
                self.order[j]=np.concatenate([rng.permutation(N) for _ in range(math.ceil(3000*128/N))])[:3000*128].reshape(-1,128)
            a=self.order[j][t-(self.edges[j-1] if j else 1)]
            return self.xpool[j][a],hashlib.sha256(self.pool(role,j)[a].tobytes()).hexdigest()
        k=r if r in ('white','edge','edgecover')else self.kind+'_'+r
        idx=c.random_index(self.name,k,t,n=len(self.pool(k,j)),k=n)
        return self.image_rows(k,j,idx)
    def get(self,r,t,n):
        j=self.phase(t)
        x,ids=self.base(r,t,n,j)
        if j and self.case=='gradual' and t-self.edges[j-1]+1<P['ramp']:
            p=(t-self.edges[j-1]+1)/P['ramp']
            y,old=self.base(r,t,n,j-1)
            # Same random mixture for all policies and no duplicate physical identity within the warm bank.
            rng=np.random.default_rng(c.seed_for('ramp',self.name,t,r))
            a=rng.permutation(n)[:round(n*p)];keep=np.zeros(n,bool);keep[a]=True
            z=y.clone();z[a]=x[a]
            if r=='online':idx=c.digest([ids,old,keep.tolist()])
            else:
                occupied={ids[i] for i in a};left=[i for i in range(n)if old[i]not in occupied]
                # A physical image may occur in both source distributions. Fill old slots without duplicates.
                dest=np.flatnonzero(~keep)
                assert len(left)>=len(dest)
                idx=list(ids)
                if len(dest):z[dest]=y[left[:len(dest)]]
                for ii,k in zip(dest,left):idx[ii]=old[k]
                assert len(set(idx))==n
            return z,idx
        if self.case=='noise' and t>=self.edges[0]:
            if self.noise_axis is None:
                ref,_=self.base('online',500,128,0)
                scale=float(ref.flatten(1).var(0,unbiased=False).sum().sqrt())*.1
                vec=np.random.default_rng(c.seed_for('noise-dir',self.name)).standard_normal(ref[0].numel())
                if self.ds=='controlled':vec-=self.gen.embedding@(self.gen.embedding.T@vec)
                self.noise_axis=torch.tensor(scale*vec/np.linalg.norm(vec),dtype=x.dtype).view(1,*ref.shape[1:])
            v=torch.randn(n,*([1]*(x.ndim-1)),generator=torch.Generator().manual_seed(c.seed_for('noise-gain',self.name,t,r)))
            x=x+v*self.noise_axis
            if self.ds!='controlled':x=x.clamp(0,1)
            if r=='online':ids=c.digest([ids,v,self.noise_axis])
        return x,ids
    def online(self,t):return self.get('online',t,128)
    def role(self,r,t,n):return self.get(r,t,n)
def step(d,tr,obs,t):
    x,h=d.online(t)
    y=tr.update(x.to(d.dev),d.name,t).cpu().tolist()
    signal=obs.update(tr.residual.cpu())
    assert all(math.isfinite(v) for v in y)
    return dict(t=t,R=signal['ema_R'],g=y[1],mse=y[2],J=y[0],order=h)
def set_status(path,**kwargs):
    c.save(path,dict(stamp=time.time(),pid=os.getpid(),**kwargs))
def digest_files(files):return {str(p.relative_to(ROOT)):c.sha(p)for p in files}
def parent_files():
    return digest_files([ROOT/k for k in ('plan.json','clocks.py','streams_new.py','parents_new.py')]+sorted(p for p in (ROOT/'engine').rglob('*')if p.suffix in ('.py','.npy','.json') and p.name!='local.json'and 'runs'not in p.parts))
def locked():
    lk=c.read(ROOT/'parent_lock.json')
    assert lk['files']==parent_files()
    return c.sha(ROOT/'parent_lock.json')
def jobs(part):
    return [(f,s)for s in P['seeds']for f in P['sources'] if part in (f,'cpu' if c.family(f)=='controlled'else 'gpu','all')]
