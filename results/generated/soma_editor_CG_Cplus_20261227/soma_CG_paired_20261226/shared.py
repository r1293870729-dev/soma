"""Inputs and immutable warm start. This module never imports probe scoring."""
import time,json,copy,os,hashlib,random,math
from pathlib import Path
import six
from six import stream,c,torch,HERE,op4
P=stream.P
ROOT=HERE
R=ROOT/'runs'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def pin(names):
    return {str(p.relative_to(ROOT)):sha(p) for p in names}
def core_hash():
    files=[ROOT/f for f in ('six.py','shared.py','plan.json','streams_new.py','clocks.py','prefix.py')]
    files+=sorted(p for p in (ROOT/'engine').rglob('*') if p.is_file() and 'runs' not in p.parts and p.suffix in ('.py','.npy','.json'))
    return c.digest(pin(files))
def require_core():
    if not __debug__ or core_hash()!=read(ROOT/'training_lock.json')['core']:raise RuntimeError('core changed')
    six.verify_base()
def write(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.part'+str(os.getpid()))
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    tmp.replace(path)
def progress(path,**data):
    write(path,dict(**data,updated=time.time(),pid=os.getpid()))
class Source(stream.Stream):
    """Hold out 128+128 S1 examples for two independent historic checks."""
    def __init__(self,f,s):
        super().__init__(f,s)
        self.fit=self.kind=='fit'
        if self.fit:self.case='stable'
        self.holdmask=set()
        if self.ds!='controlled':
            if os.environ.get('REQUIRE_MPS')=='1' and self.dev!='mps':
                raise RuntimeError('Expected Metal GPU')
            if not self.fit:
                pool=super().pool('test_warm',0)
                self.holdmask={self.a.ids[i].tobytes() for i in pool[:256]}
                assert len(self.holdmask)==256
                self.maps={}
    def pool(self,r,j):
        a=super().pool(r,j)
        if r=='test_warm' and self.holdmask:
            key=('usable-warm',j)
            if key not in self.maps:
                self.maps[key]=c.np.array([i for i in a if self.a.ids[i].tobytes() not in self.holdmask])
            a=self.maps[key];assert len(a)>=256
        return a
    def anchor(self):
        if self.ds=='controlled':
            return self.gen_inputs('hold',500,256)
        if self.fit:
            return self.role('audit',500,256)
        ids=super().pool('test_warm',0)[:256]
        return self.a.read(0,ids,0),[self.a.ids[i].tobytes().hex() for i in ids]
    def gen_inputs(self,role,t,n):
        sample=self.gen.role(self.seed,'frozen-'+role+str(t),0,n)
        return torch.from_numpy(sample['x']),list(sample['ids'])

def key(f,s,arch):return R/f'{f}_{s}'/arch
def new_parent(d,arch):
    tr,obs=c.build(d)
    m,o=six.four_node_fixture(*tr.snapshot(),d.name,0)
    # Make all base weights identical, including the latent maps and graph.
    if arch!='linear':
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(c.seed_for('graph-matrices',d.name))
            a=c.SOMA(d.ds,m.cids.copy(),m.nids.copy(),m.A,family=arch)
        missing,extra=a.load_state_dict(m.state_dict(),strict=False)
        assert set(missing)==set(a.paths) and not extra
        a.next_cid=m.next_cid;a.next_nid=m.next_nid
        m=a;o=c.Adam(m)
    op4.registry(m,o)
    return c.Train(m,o,d.dev),obs
def fingerprint(tr):
    m=tr.m
    return c.digest({k:v for k,v in m.state_dict().items() if k not in m.paths})
def save_state(path,tr,obs):
    pack=c.freeze(tr)
    for v in pack['optimizer']['slots'].values():v['age']=v['age'].int()
    c.checkpoint(path,dict(pack=pack,observer=obs.pack()))
def restore(d,path):
    pair=c.fileload(path)
    tr=c.thaw(pair['pack'],d.dev)
    ob=c.st.make_obs(d);ob.load(pair['observer'])
    assert c.digest(ob.pack())==c.digest(pair['observer'])
    return tr,ob
