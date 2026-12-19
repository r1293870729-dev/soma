"""Label-free deterministic residual edit using a shared SOMA representation.

The optional readout is a real encoder extension and a linear decoder skip. Its
inputs at inference are the current hidden state and posterior means only.
The decoder never receives the raw input or the true residual.
"""
from parents import HERE, np, torch, json, math
from dataclasses import dataclass
SPEC=json.loads((HERE/'spec.json').read_text())
CONFIG=SPEC['cost']
RANKS=CONFIG['ranks']

@torch.no_grad()
def vectors(model,x):
    h=model.encoder(x).flatten(1)
    c,r=model.mu_c(h),model.mu_r(h)
    pred=model.decode(c,r)[0].flatten(1)
    return (h.double(),torch.cat([c,r],1).double(),pred.double())

@dataclass
class Head:
    kind:str
    rank:int
    A:object=None
    W:object=None
    V:object=None
    offset:object=None
    def cost(self):
        if self.kind=='base':return 0.
        # One decoder affine correction shared by all non-base candidates.
        # Every extra unit stores one encoder row plus a bias and one decoder column.
        n=CONFIG['nref'];k=self.rank;dc=4
        p=self.A.numel()+self.W.numel()+self.V.numel()+self.offset.numel()
        return CONFIG['coefficient']*(math.log((dc+k+1)/(dc+1))+.5*p*math.log(n))/n
    def code(self,h,z):
        if not self.rank:return z
        return torch.cat([z,h@self.W+self.offset],1)
    def decode(self,pred,codes):
        if self.kind=='base':return pred
        n=len(self.A)-1
        return pred+self.A[0]+codes[:,:n]@self.A[1:]+codes[:,n:]@self.V
    def loss(self,data):
        h,z,p,x=data
        err=x-self.decode(p,self.code(h,z))
        return err.square().sum(1)/ (2*CONFIG['sigma']**2)+self.cost()
    def pack(self):
        return dict(kind=self.kind,rank=self.rank,A=self.A,W=self.W,V=self.V,offset=self.offset)

def grab(d,m,t):
    """Current two ten-step blocks plus two blocks preceding them by 200 steps."""
    w=[];a=[];b=[];groups=[]
    for at in (t-210,t-200,t-10,t):
        # Only obtain features, never read labels or stage identity here.
        bank=d.bank(at)
        def last(role):
            block=bank[role]
            ids=[j for j,v in enumerate(block['arrivals']) if v==at]
            assert len(ids)==128
            groups.append({block['ids'][i] for i in ids})
            assert len(groups[-1])==128
            return block['x'][ids]
        w.append(last('candidate-warm'))
        y=last('candidate-eval')
        a.append(y[:64]);b.append(y[64:])
    assert len(set.union(*groups))==1024
    def encode(parts):
        x=torch.cat(parts)
        return (*vectors(m,x),x.flatten(1).double())
    return encode(w),encode(a),encode(b)

def fit(m,data):
    h,z,p,x=data
    one=torch.ones(len(z),1,dtype=z.dtype)
    z1=torch.cat((one,z),1)
    target=x-p
    Zplus=torch.linalg.pinv(z1)
    # Fit all gain explainable by a decoder-only change before adding coordinates.
    A=Zplus@target
    Hcoef=Zplus@h
    F=h-z1@Hcoef
    R=target-z1@A
    g=F.T@F
    ridge=(g.trace()/g.shape[0]).clamp_min(torch.finfo(g.dtype).eps)
    weights=torch.linalg.solve(g+ridge*torch.eye(g.shape[0],dtype=g.dtype),F.T@R)
    predicted=F@weights
    _,s,vt=torch.linalg.svd(predicted,full_matrices=False)
    # Fold the orthogonalization into a plain affine readout of h.
    with torch.no_grad():
        mweight=torch.cat([m.mu_c.weight,m.mu_r.weight]).double().T
        bias=torch.cat([m.mu_c.bias,m.mu_r.bias]).double()
    absorbed=mweight@Hcoef[1:]
    intercept=Hcoef[0]+bias@Hcoef[1:]
    heads=[Head('base',0)]
    for k in RANKS:
        if k and (k>len(s) or float(s[k-1])<1e-10):continue
        v=vt[:k].contiguous().clone()
        U=weights@v.T
        W=U-absorbed@U;offset=-(intercept@U)
        item=Head('grow' if k else 'refit',k,A,W,v,offset)
        assert item.cost()>0 and torch.isfinite(item.loss(data)).all()
        if k:
            # In float32 the live encoder outputs differ slightly from folding in float64.
            assert torch.allclose(h@W+offset,F@U,rtol=1e-3,atol=1e-4)
        heads.append(item)
    return heads

def delta(x,y):
    gap=x-y
    return float(gap.mean()),float(gap.std(unbiased=True)/math.sqrt(len(gap)))

def decide(previous,heads,select,verify,limit=None):
    """Select only on the first half. Do not try a second candidate after a rejection."""
    enabled=[q for q in heads if limit is None or q.rank<=limit]
    choices=[previous]+enabled
    losses=[q.loss(select) for q in choices]
    best=min(range(len(losses)),key=lambda j:float(losses[j].mean()))
    eligible=[]
    for j,q in enumerate(choices):
        diff,se=delta(losses[j],losses[best])
        if diff<=se:eligible.append(j)
    # Keep the previous head on an exact tie. Simpler rank pays a smaller cost.
    ix=min(eligible,key=lambda j:(choices[j].rank,choices[j].cost(),j))
    winner=choices[ix]
    comparisons={'keep':previous}
    if winner.kind!='base':comparisons['base']=heads[0]
    if winner.rank:comparisons['refit']=heads[1]
    test=winner.loss(verify)
    gaps={k:delta(v.loss(verify),test) for k,v in comparisons.items()}
    keep=ix!=0 and all(mu>2*se for mu,se in gaps.values())
    record=dict(old=previous.kind,old_rank=previous.rank,proposed=winner.kind,k=winner.rank,
        costs=[t.cost() for t in choices],names=['keep']+[q.kind+str(q.rank) for q in enabled],
        selection=[float(x.mean()) for x in losses],confirmation=gaps,accepted=keep,
        installed_rank=winner.rank if keep else previous.rank)
    return (winner if keep else previous),record
