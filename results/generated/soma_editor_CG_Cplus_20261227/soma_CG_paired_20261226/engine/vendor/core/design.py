from pathlib import Path
import os,sys,time,math,copy,json,hashlib
HERE=Path(__file__).resolve().parent
os.environ.setdefault("KMP_USE_SHM","0")
sys.path[:0]=[str(HERE/'reference/src'),str(HERE/'vendor')]
from common import C,np,torch,digest,read,save,checkpoint,sha,seed_for
from model import SOMA,Adam,initialize,noise,objective,regularize,kl_to_structured_prior
from observer import Projection,Observer
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
NREF=2048
DEVICE=os.environ.get("SOMA_DEVICE","mps")
def copy_pair(m,o):
    child=SOMA.unpack(m.pack())
    return child,Adam.unpack(child,o.pack())
def pack_pair(m,o):return dict(model=m.pack(),optimizer=o.pack())
def load_pair(path):
    p=torch.load(path,map_location='cpu',weights_only=True)
    m=SOMA.unpack(p['model'])
    return m,Adam.unpack(m,p['optimizer'])
class Train:
    """Each registered Adam coordinate keeps its original age. Flatten only for arithmetic."""
    def __init__(self,m,o,device=DEVICE):
        self.device=device;self.m=m.to(device);self.steps=o.updates
        self.named=list(m.named_parameters());self.ns=[v.numel() for _,v in self.named]
        self.hist={k:v.to(device) for k,v in o.history.items()}
        self.mx,self.vx,self.age=[torch.cat([o.s[k][key].flatten() for k,_ in self.named]).to(device,dtype=torch.float32) for key in ['m','v','age']]
        self.count=self.mx.numel()
    @torch.no_grad()
    def snapshot(self):
        m=SOMA.unpack(self.m.pack());o=Adam(m);o.updates=self.steps
        o.history={k:v.detach().cpu().clone() for k,v in self.hist.items()}
        for key,slot in [('m',self.mx),('v',self.vx),('age',self.age)]:
            for (k,p),val in zip(self.named,slot.cpu().split(self.ns)):
                o.s[k][key].copy_(val.view(p.shape))
        return m,o
    def update(self,x,pair,t,role='online'):
        m=self.m;m.zero_grad(set_to_none=True)
        eps=noise(m,pair,role,t,len(x)).to(self.device)
        total,v,hat=objective(m,x,eps,self.hist)
        self.residual=(hat.detach()-x)
        # Optional isolated branch update. It cannot write gradients to the parent.
        if hasattr(self,'on_fit'):self.on_fit(x,pair,t,role)
        total.backward()
        with torch.no_grad():
            g=torch.cat([p.grad.reshape(-1) for _,p in self.named]);rms=g.square().mean().sqrt()
            c=C['optimizer'];b1=c['beta1'];b2=c['beta2']
            self.mx.mul_(b1).add_(g,alpha=1-b1)
            self.vx.mul_(b2).addcmul_(g,g,value=1-b2)
            self.age.add_(1.)
            delta=(self.mx/(1-b1**self.age))/((self.vx/(1-b2**self.age)).sqrt()+c['epsilon'])
            for (_,p),d in zip(self.named,delta.split(self.ns)):p.add_(d.view(p.shape),alpha=-c['lr'])
            m.B.sub_(m.B.mean(0))
            m.B.mul_((10*math.sqrt(len(m.nids))/m.B.norm().clamp_min(1.e-20)).clamp_max(1.))
            self.steps+=1
            return torch.stack([total,rms,v['mse'],v['kl'],v['aux']]).detach()
    @torch.no_grad()
    def resid(self,x):
        c,_,r,_=self.m.encode(x)
        return self.m.decode(c,r)[0]-x
def values(z):
    x=z.cpu().numpy()
    if not np.isfinite(x).all():raise FloatingPointError('objective or gradient not finite')
    return x.tolist()
if __name__=='__main__':
    m=initialize('cifar',123);r=Train(m,Adam(m))
    for n in [128,64]:
        x=torch.rand(n,3,32,32,generator=torch.Generator().manual_seed(23)).to(DEVICE)
        for t in range(1,36):
            if t==6:start=time.monotonic()
            z=r.update(x,'bench',t)
            if t%10==0:res=r.resid(x[:64]).cpu()
            v=values(z)
        print('per update',n,(time.monotonic()-start)/30.,v)
    m,o=r.snapshot()
    print('state',o.updates,digest(m.pack()))

