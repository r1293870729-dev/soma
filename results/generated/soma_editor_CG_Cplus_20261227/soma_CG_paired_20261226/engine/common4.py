"""Frozen development parents. Historical source tree is vendored read-only."""
import os,sys,math,json,time,hashlib,statistics,csv,random,copy
from pathlib import Path
from collections import Counter,defaultdict
from statistics import fmean as mean
ROOT=Path(__file__).resolve().parent
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',MKL_NUM_THREADS='1',KMP_USE_SHM='0')
sys.path.insert(0,str(ROOT/'vendor'))
import streams as st
from design import Train,C,np,torch,objective,noise,digest,seed_for,copy_pair
from common import checkpoint,read,save,sha
from model import Adam,SOMA
from editor import construct
from topology import describe,check
from image_assets import Images
from data import DEFS
from signal_v03 import FixedPsi,SignalConfig
from policies import detect,H
from assess import head
P=read(ROOT/'plans/parents.json')
C['model']['beta_kl']=P['beta_kl']
CFG=SignalConfig(64,.1,.05,1e-12,1e-10,'auto')
MARKS=[-100,-50,0,1]+list(range(50,501,50))
def family(f):return 'controlled' if f in P['families'][:2]else f
def label(f,s):return f'{f}_{s}'
def taskset(ds):return st.VARIABLES if ds=='controlled'else DEFS[ds]
def device(f):
    if family(f)=='controlled':return 'cpu'
    return 'mps' if torch.backends.mps.is_available() else 'cpu'
def training_clone(tr):return Train(*tr.snapshot(),device=tr.device)
def state(tr):return digest([tr.m.pack(),tr.mx,tr.vx,tr.age,tr.hist,tr.steps])
def freeze(tr):
    m,o=tr.snapshot()
    return dict(model=m.pack(),optimizer=o.pack(),step=tr.steps)
def thaw(p,dev):
    m=SOMA.unpack(p['model']);o=Adam.unpack(m,p['optimizer'])
    q=Train(m,o,dev);assert q.steps==p['step']
    return q
def fileload(p):return torch.load(p,weights_only=True,map_location='cpu')
def table(file,rows):
    f=ROOT/file;f.parent.mkdir(exist_ok=True,parents=True)
    tmp=f.with_suffix('.part')
    with tmp.open('w',newline='',encoding='utf-8-sig')as h:
        if rows:
            w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(f)
def random_index(*args,n,k):
    return np.random.default_rng(seed_for(*args)).choice(n,k,replace=False)
def split_assets(a,ds):
    # Split by physical identity once, lock before making random training orders.
    path=ROOT/'plans'/(ds+'_roles.npy');meta=path.with_suffix('.json')
    identity=sha(a.cache/(ds+'_hashes.npy'))
    if path.exists() and meta.exists():
        d=read(meta);assert sha(path)==d['sha'] and d['source']==identity
        return d['roles'],np.load(path,allow_pickle=False)
    sizes=dict(white=512,edge=1280,edgecover=1280,fit_train=1024,cover_train=1024,
         fit_warm=256,fit_eval=256,fit_audit=256,fit_future=256,
         cover_warm=256,cover_eval=256,cover_audit=256,cover_future=256,
         test_warm=512,test_eval=512,test_audit=512,test_future=256,
         probe_train=512,probe_val=256,probe_test=512)
    roles={q:i+1 for i,q in enumerate([*sizes,'test_train'])}
    unique,inv=np.unique(a.ids,return_inverse=True);inv=inv.flatten()
    seen=np.zeros(len(unique),bool);groups=[]
    for pool in a.pools:
        g=np.unique(inv[pool]);groups.append(g[~seen[g]]);seen[g]=True
    assert seen.all()
    for trial in range(1000):
        code=np.zeros(len(unique),np.uint8)
        for j,group in enumerate(groups):
            if not len(group):continue
            pp=np.random.default_rng(seed_for('q2physical',ds,j,trial)).permutation(group)
            for name,n in sizes.items():
                if j and not name.startswith(('test_','probe_')):continue
                code[pp[:n]]=roles[name];pp=pp[n:]
            assert len(pp)>=1024
            code[pp]=roles['test_train']
        v=code[inv];assert v.min()>0
        ok=True
        for name,j,col,n in DEFS[ds]:
            pool=a.pools[j]
            for role in ['probe_train','probe_val','probe_test']:
                subset=pool[v[pool]==roles[role]]
                _,first=np.unique(a.ids[subset],return_index=True)
                if len(np.unique(a.labels[subset[first],col]))!=n:ok=False;break
            if not ok:break
        if ok:break
    else:raise RuntimeError('missing class')
    ix=np.argsort(a.ids);assert not np.any((a.ids[ix][1:]==a.ids[ix][:-1])&(v[ix][1:]!=v[ix][:-1]))
    np.save(path,v)
    save(meta,dict(sha=sha(path),source=identity,roles=roles,overlap=0,support_attempt=trial,
        counts={name:int((code==num).sum()) for name,num in roles.items()},identities=len(unique)))
    return roles,v
class Source:
    def __init__(self,f,s):
        self.fam=f;self.seed=s;self.ds=family(f);self.name=label(f,s);self.w=4
        self.kind='fit' if s==P['fit']else 'cover' if s==P['cover']else 'test'
        self.edges=[900+seed_for('q2clock',s,i)%201+i*1000 for i in range(2)] if self.kind=='test'else [4001,5001]
        self.folder=ROOT/'runs'/self.name; self.folder.mkdir(parents=True,exist_ok=True)
        self.defs=taskset(self.ds);self.dev=device(f)
        self.xpool={};self.maps={};self.order={};self.ids={}
        if self.ds=='controlled':
            self.gen=st.generator(f)
        else:
            v=read(ROOT/'local.json')
            if 'SOMA_IMAGE_PROJECT'in os.environ:v['image_project']=os.environ['SOMA_IMAGE_PROJECT']
            if 'SOMA_OLD_PROJECT'in os.environ:v['old_data_project']=os.environ['SOMA_OLD_PROJECT']
            self.a=Images(f,dict(paths=v));self.a.load()
            if f=='dsprites':
                self.a.labels=self.a.labels.copy();self.a.labels[:,4]%=39
            self.roles,self.codes=split_assets(self.a,f)
    def phase(self,t):return int(t>=self.edges[0])+int(t>=self.edges[1])
    def pool(self,role,j):
        key=(role,j)
        if key not in self.maps:
            ix=self.a.pools[j];ix=ix[self.codes[ix]==self.roles[role]]
            _,a=np.unique(self.a.ids[ix],return_index=True);ix=ix[a]
            if role.endswith('_train')and not role.startswith('probe')and len(ix)>4096:
                ix=ix[random_index('cap-train',self.fam,j,self.seed,n=len(ix),k=4096)]
            self.maps[key]=ix
        return self.maps[key]
    def image_rows(self,r,j,ix):
        ix=self.pool(r,j)[ix];keys=[x.tobytes().hex() for x in self.a.ids[ix]]
        return self.a.read(j,ix,j),keys
    def online(self,t):
        j=self.phase(t)
        if self.ds=='controlled':
            q=self.gen.role(self.seed,'online:'+str(t),j,128);return torch.from_numpy(q['x']),q['observation_sha256']
        r=self.kind+'_train'
        if j not in self.xpool:
            ix=self.pool(r,j)
            self.xpool[j]=self.a.read(j,ix,j)
            rng=np.random.default_rng(seed_for('ordered-epoch',self.name,j))
            n=len(ix);self.order[j]=np.concatenate([rng.permutation(n)for _ in range(math.ceil(3000*128/n))])[:3000*128].reshape(-1,128)
        a=self.order[j][t-1-(self.edges[j-1]-1 if j else 0)]
        return self.xpool[j][a],hashlib.sha256(self.pool(r,j)[a].tobytes()).hexdigest()
    def role(self,r,t,n):
        j=self.phase(t)
        if self.ds=='controlled':
            v=self.gen.role(self.seed,'q2-'+r+':'+str(t),j,n);return torch.from_numpy(v['x']),list(v['ids'])
        key=r if r in ('white','edge','edgecover')else self.kind+'_'+r
        idx=random_index(self.name,key,t,n=len(self.pool(key,j)),k=n)
        return self.image_rows(key,j,idx)
    def probe(self,j):
        if self.ds=='controlled':return st.Stream.probe(self,j)
        out={};cols=[(c,k)for n,b,c,k in self.defs if b==j]
        for r,n in [('probe_train',512),('probe_val',256),('probe_test',512)]:
            p=self.pool(r,j);rng=np.random.default_rng(seed_for('support',self.name,j,r))
            lab=self.a.labels[p];reserved=set()
            for c,k in cols:
                for v in range(k):reserved.add(int(rng.choice(np.flatnonzero(lab[:,c]==v))))
            rest=np.setdiff1d(np.arange(len(p)),sorted(reserved))
            idx=rng.permutation(np.r_[sorted(reserved),rng.choice(rest,n-len(reserved),replace=False)]).astype(int)
            x,ids=self.image_rows(r,j,idx)
            out[r.replace('_','-')]=dict(x=x,ids=ids,labels=lab[idx])
        return out
def build(d):
    m,o=st.init(d)
    m,o,_=construct(m,o,dict(op='split',index=0),d.name,0)
    assert len(m.cids)==4 and len(m.nids)==2
    return Train(m,o,device=d.dev),st.make_obs(d)
@torch.no_grad()
def reference(d,tr,obs):
    groups={};ids={}
    for r,n in [('white',512),('edge',1280),('edgecover',1280)]:
        x,ids[r]=d.role(r,500,n)
        parts=[]
        for i,b in enumerate(x.split(64)):
            xx=b.to(d.dev);eps=noise(tr.m,d.name,'ref-'+r,i,len(b)).to(d.dev)
            y=tr.m(xx,eps)[0];parts.append(obs.proj((xx-y).cpu()).double().numpy())
        groups[r]=np.vstack(parts)
    assert len(set(sum(ids.values(),[])))==3072
    signal=FixedPsi.fit(groups['white'],groups['edge'],CFG,ids)
    cover=signal.coverage(groups['edgecover'])
    return signal,dict(hash=signal.reference_hash(),edge=signal.edge,cover=cover,role_hash={r:digest(v)for r,v in ids.items()})
def mark(d,name,**args):
    save(d.folder/(name+'.json'),dict(clock=time.strftime('%Y-%m-%d %H:%M:%S'),**args))
def epoch_clock():return time.monotonic()

