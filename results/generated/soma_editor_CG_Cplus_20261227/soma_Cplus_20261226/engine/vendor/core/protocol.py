from design import *
from signal_v03 import FixedPsi,SignalConfig
from image_assets import Images
SEEDS=[4201,4202,4203]
STABLE=[5201,5202]
ARMS=['ema_R','manual_Psi','magnitude','periodic','random']
LAM=[1.,.1,.01]
SOURCES=['clean','motion_blur_3','frost_3']
PLAN=dict(scope='CIFAR-10/CIFAR-10-C development only. Reuses previous physical source definition; not a blind test.',sources=SOURCES,
 seed=SEEDS,stable=STABLE,train_steps=3000,stable_steps=1700,settings=C,method=ARMS,
 arms='Five event-blind schedules plus no-edit on one common unedited trajectory. C04 first requested opportunity at each fixed 500-update evaluation interval, including the two transition intervals 1001-1500 and 2001-2500. Requests prior to boundaries never count as hits. No deployment multi-edit claim.',
 trigger='Every 10 updates starting 550, means of 5 readings, gradient / median preceding 20 nonoverlapping checks. Gtheta stable 95th percentile; two joint crossings. Select smallest threshold attaining closest rate <=10/1000 of eligible. Independent cover, no retuning. Periodic each 100th eligible, random Bernoulli .01. Also record absolute gate availability.',
 observation='Frozen seeded 3072-to-64 pixel projection shared by all, first 64 input images, posterior mean residual before each step; EMA-R historical readout, fixed Psi at 500 and raw whitened variance (projected image development variant, no ResNet).',
 validation='Primary lambda=1, delta=0 transferred from controlled without tuning. Sensitivity lambda=.1,.01. Stable independent virtual inspections and forced stable diagnostics. Rank by stable-calibrated warm evidence empirical midrank per operator, not penalty. Causal disjoint physical warm/eval/audit pools, 512 each via last 4 arrivals of 128, no repeats within check, finite roles reused across checks.',
 editing='Initial K=1,dc=1,dr=4. T3 leaf split, grow, P3 exact rank bound, Nref 2048, active KL 0.01. 2 legal candidates evaluated per selected snapshot, first acceptable. Shared 20x64 keyed warm order and latent prefix, 4 common posterior samples on full eval block. Actual branch and equal warm null separately audited. Labels never used for decisions.',
 endpoints='Main: mean held-out balanced accuracy of fixed 10-class probes on clean, blur and frost at parent step 3000. Timing: paired decisions in the first 500 updates after each boundary. S1 retention and current corruption separately. Follow through fixed event endpoint, later inspections disabled. Additionally forced offset 10 diagnostic using warm null vs both operations. All candidate outcomes decoupled from the main parent. No per-step probe interpolation.',
 rule='S1 alone before 1001; S1+S2 before 2001, then all 3. Same fixed examples and LBFGS recipe. Probe training, validation and held-out 512/256/512 independently assigned from training/acceptance. Single seed per draw has disjoint roles, same physical roles between S2 and S3. Distinct stable and changing pools.')
def freeze():
    p=HERE/'plan.json'
    if p.exists():assert read(p)==PLAN
    else:save(p,PLAN)
def assets():
    a=Images('cifar',dict(paths=C['image_paths']));a.load()
    assert len(np.unique(a.ids))==60000 and a.labels.shape==(60000,1)
    from torchvision.datasets import CIFAR10
    for i in range(3):
        x=a.images[0] if i==0 else a.images[i][20000:30000]
        h=np.array([np.void(hashlib.sha256(v.tobytes()).digest())for v in x],dtype='V32')
        assert np.array_equal(h,a.obs[i])
    y=np.load(a.old/'data/CIFAR-C/labels.npy',allow_pickle=False)[20000:30000]
    assert np.array_equal(a.labels[50000:,0],y)
    assert np.array_equal(a.labels[:50000,0],np.array(CIFAR10(str(a.old/'data/cifar10'),train=True,download=False).targets))
    raw=CIFAR10(str(a.old/'data/cifar10'),train=False,download=False)
    assert np.array_equal(y,np.asarray(raw.targets))
    assert np.array_equal(a.ids[50000:],np.array([np.void(hashlib.sha256(v.tobytes()).digest()) for v in raw.data],dtype='V32'))
    return a
def partition(a):
    # Fixed between seeds, no identity can change its role. Same identities for two corruptions.
    out={};rr=np.random.default_rng(seed_for('cifar-t3-roles-20261214'))
    clean=rr.permutation(50000);corr=50000+rr.permutation(10000)
    for i,group in enumerate(['cal','cover','clean','corrupt']):
        pool=clean[15000*i:15000*(i+1)] if i<3 else corr
        n={'probe-train':512,'probe-val':256,'probe-test':512,'warm':1024,'eval':1024,'audit':1024,'validation':1024,'train':4096}
        if group!='corrupt':n.update(white=512,edge=2048,edge_cover=2048)
        assert sum(n.values())<=len(pool)
        out[group]={};start=0
        for key,num in n.items():
            v=pool[start:start+num];start+=num;out[group][key]=v
            if key.startswith('probe'):assert len(np.unique(a.labels[v]))==10
    allids=np.concatenate([z for h in out.values() for z in h.values()])
    assert len(np.unique(a.ids[allids]))==len(allids)
    spec=dict(groups=out,identity_count=len(allids),labels_sha=hashlib.sha256(a.labels.tobytes()).hexdigest(),
              physical_sha=hashlib.sha256(a.ids.tobytes()).hexdigest(),observation_sha=[hashlib.sha256(x.tobytes()).hexdigest()for x in a.obs])
    path=HERE/'checks/roles.json'
    if path.exists():assert read(path)['groups']=={k:{s:z.tolist()for s,z in h.items()}for k,h in out.items()}
    else:save(path,spec)
    return out
class Data:
    def __init__(self,a,parts,seed):
        self.a=a;self.parts=parts;self.seed=seed;self.name='cifar_t3_'+str(seed)
        self.stable=seed in STABLE
        self.dest=HERE/'runs'/str(seed)
        self.proj=Projection('cifar',1771)
        self.cache={};self.order={}
    def stage(self,t):return 0 if self.stable else (t-1)//1000
    def ids(self,s,role):
        key=('cal' if self.seed==STABLE[0] else 'cover') if self.stable else ('clean' if s==0 else 'corrupt')
        return self.parts[key][role]
    def block(self,s,role):
        tag=(s,role)
        if tag not in self.cache:
            self.cache[tag]=self.a.read(s,self.ids(s,role),s)
        return self.cache[tag]
    def online(self,t):
        s=self.stage(t)
        if s not in self.order:
            rng=np.random.default_rng(seed_for('order',self.name,s))
            self.order[s]=np.concatenate([rng.permutation(4096)for _ in range(54)])
        start=(t-1-(0 if self.stable else 1000*s))*128;ix=self.order[s][start:start+128]
        assert len(ix)==128
        return self.block(s,'train')[ix],hashlib.sha256(self.ids(s,'train')[ix].tobytes()).hexdigest()
    def bank(self,t):
        out={};assert t%10==0
        for role in ['warm','eval','audit']:
            # Circular draw. Every 2 consecutive checks use complementary halves.
            k=(t//10)-1;idx=np.random.default_rng(seed_for('arrive',self.name,role,k//2)).permutation(1024)
            idx=idx[(k%2)*512:((k%2)+1)*512];arrivals=np.arange(t-3,t+1).repeat(128)
            s=self.stage(t);assert self.stage(t-3)==s
            out[role]=dict(x=self.block(s,role)[idx],ids=self.ids(s,role)[idx].tolist(),arrivals=arrivals.tolist())
        assert len(set(i for v in out.values() for i in v['ids']))==1536
        return out
def smooth(rows):
    ans=[]
    for t in range(550,len(rows)+1,10):
        x={k:float(np.mean([rows[j-1][k] for j in range(t-40,t+1,10)])) for k in ['g']+ARMS[:3]}
        x['absolute']=x['g'];x['g']/=max(float(np.median([rows[j-1]['g']for j in range(t-240,t-40,10)])),1e-12)
        x['t']=t;ans.append(x)
    return ans
def trigger(dx,key,G,h):
    n=0;fires=[]
    for v in dx:
        n=n+1 if v['g']<G and v[key]>h else 0
        if n==2:fires.append(v['t']);n=0
    return fires
def gates(rows):
    dx=smooth(rows);G=float(np.quantile([v['g'] for v in dx],.95));n=sum(v['g']<G for v in dx)
    r=dict(G=G,absG=float(np.quantile([v['absolute'] for v in dx],.95)),eligible=n)
    for key in ARMS[:3]:
        grid=sorted(set(x[key] for x in dx))
        # Pick the closest empirical rate below the cap.
        opts=[(10-1000*len(trigger(dx,key,G,h))/n,h)for h in grid if 1000*len(trigger(dx,key,G,h))/n<=10]
        r[key]=min(opts)[1]
    return r
def schedule(rows,r,seed):
    dx=smooth(rows);e=[v['t']for v in dx if v['g']<r['G']]
    req={key:trigger(dx,key,r['G'],r[key])for key in ARMS[:3]}
    req['periodic']=e[99::100]
    rng=np.random.default_rng(seed_for('random-trig',seed));req['random']=[t for t in e if rng.random()<.01]
    first={k:[next((t for t in v if s<t<=s+500),None) for s in range(500,len(rows),500)] for k,v in req.items()}
    return dict(eligible=e,absolute=[v['t'] for v in dx if v['absolute']<r['absG']],requests=req,first=first,dx=dx)

