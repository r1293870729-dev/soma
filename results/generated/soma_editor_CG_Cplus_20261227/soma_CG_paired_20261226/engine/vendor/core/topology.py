"""P3 structural cost, graph constraints and auditable candidate ranking."""
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from design import C, torch, math, NREF, copy_pair
from editor import construct
from evidence import raw_proposals

OPS=['split','merge','grow','prune','add','remove']
@lru_cache(None)
def log_partition(k):
    # Connected weighted labeled graphs: subtract all proper root components.
    # x^(E-k+1), x=1/k. Use exact rationals through the subtraction.
    x=Fraction(1,k)
    all_graphs=[(1+x)**math.comb(n,2) for n in range(k+1)]
    conn={1:Fraction(1)}
    for n in range(2,k+1):
        conn[n]=all_graphs[n]-sum(math.comb(n-1,j-1)*conn[j]*all_graphs[n-j]
                                  for j in range(1,n))
    return math.log(float(conn[k]/x**(k-1)))

def connected(a):
    seen={0}
    work=[0]
    graph=a.tolist()
    while work:
        i=work.pop()
        for j,v in enumerate(graph[i]):
            if v and j not in seen:
                work.append(j)
                seen.add(j)
    return len(seen)==len(a)

def check(a,policy):
    k=len(a)
    if not (1<=k<=C['model']['Kmax'] and a.shape==(k,k) and
            torch.equal(a,a.T) and not a.diag().any() and
            bool(((a==0)|(a==1)).all()) and connected(a)):
        raise ValueError('Need a connected undirected binary loop-free graph')
    e=int(a.sum())//2
    if policy=='T1' and e!=k*(k-1)//2:
        raise ValueError('non-clique in T1')
    if policy=='T2' and e!=k-1:
        raise ValueError('non-tree in T2')
    return e

def rank(x):
    s=torch.linalg.svdvals(x)
    return int((s>max(1.,float(s.max()))*max(x.shape)*torch.finfo(x.dtype).eps).sum())

@torch.no_grad()
def describe(m):
    a=m.A.double()
    e=check(a,'T3')
    k,d=m.B.shape
    assert 1<=d<=C['model']['dcmax'] and k==len(m.nids) and d==len(m.cids)
    assert m.input_proj.in_features==3*d+4
    h=m.input_proj.out_features
    H=torch.eye(k,dtype=torch.float64)-torch.ones_like(a)/k
    b=H@m.B.double()
    loops=a+torch.eye(k,dtype=torch.float64)
    z=loops.sum(1).rsqrt()
    T=loops*z[:,None]*z[None,:]
    rT=rank(H@T@H)
    r0=rank(b)
    s1=H@T@b
    joint=rank(torch.cat([b,s1],1))
    rcap=min(k-1,2*d,d+rT)
    assert 0<=r0<=joint<=rcap
    # Original linear rank bound is not a bound on sample-conditioned nonlinear readouts.
    if m.family!='linear':rcap=min(k-1,d)+d
    extra=sum(getattr(m,n).numel() for n in m.paths)
    P=2*(h+1)*d+h*d+(k-1)*d+h*rcap+extra
    q=e-k+1
    la=log_partition(k)+q*math.log(k)
    D=math.log1p(k)+math.log1p(d)+la
    return dict(K=k,dc=d,E=e,family=m.family,extra=extra,total_params=sum(p.numel() for p in m.parameters()),cycles=q,graph_nats=la,D=D,P=P,r_cap=rcap,
                r_A=rT,r0=r0,r_joint=joint,r_extra=joint-r0,s1_norm=float(s1.norm()),
                edges=[[m.nids[i],m.nids[j]] for i,j in combinations(range(k),2) if a[i,j]])
def unscaled(a,b):
    return (max(0.,b['D']-a['D'])+max(0,b['P']-a['P'])*.5*math.log(NREF))/NREF
def evaluate_gate(candidate,lam,delta):
    cost=lam*candidate['unit_cost']
    surplus=candidate['gain']-cost-delta
    return dict(cost=cost,surplus=surplus,passed=surplus>0)

@torch.no_grad()
def edge_items(m,x):
    # Responsibilities for all and only already-arrived warm observations.
    w=m.responsibilities(m.encode(x)[0]).double()
    norm=w.norm(dim=0)
    unit=w/norm.clamp_min(1e-12)
    sim=(unit.T@unit).clamp(0.,1.)
    proposals=[]
    for i,j in combinations(range(len(m.nids)),2):
        if min(float(norm[i]),float(norm[j]))<=1e-12:
            continue
        s=float(sim[i,j])
        if m.A[i,j]:
            test=m.A.clone()
            test[i,j]=test[j,i]=0
            if not connected(test):
                continue
            op='remove'
        else:
            op='add'
        proposals.append(dict(op=op,left=i,right=j,cosine=s,evidence=s if op=='add' else 1-s))
    return proposals

def key(p):
    return (OPS.index(p['op']),p.get('index',p.get('left',-1)),p.get('right',-1))
def proposals(m,x,projection,pair,t):
    raw=raw_proposals(m,x,projection,pair,t)+edge_items(m,x)
    best={}
    for p in sorted(raw,key=key):
        op=p['op']
        if op=='merge' and m.A[p['left'],p['right']]==0:
            continue
        if not math.isfinite(p['evidence']):
            raise ValueError('Nonfinite proposal')
        if op not in best or p['evidence']>best[op]['evidence']:
            best[op]=p
    return best

def ranked(best,cdf,policy):
    items=[]
    for op,z in best.items():
        if op in ('add','remove') and policy!='T3':
            continue
        ref=cdf[op]
        assert len(ref)>=8, ('Insufficient rank support',op)
        val=z['evidence']
        q=(1+sum(x<val for x in ref)+.5*sum(x==val for x in ref))/(1+len(ref))
        items.append(dict(z,percentile=q))
    return sorted(items,key=lambda p:(-p['percentile'],key(p)))[:C['editor']['max_candidates']]

def change(m,o,p,pair,t,policy):
    check(m.A,policy)
    op=p['op']
    if op in ('add','remove'):
        i,j=p['left'],p['right']
        if policy!='T3' or i>=j or i<0 or j>=len(m.nids) or bool(m.A[i,j])!=(op=='remove'):
            raise ValueError('Illegal edge operation')
        child,co=copy_pair(m,o)
        child.A[i,j]=child.A[j,i]=int(op=='add')
    else:
        if op=='merge' and not m.A[p['left'],p['right']]:
            raise ValueError('Only adjacent contraction is allowed')
        child,co,_=construct(m,o,p,pair,t)
        if op=='split' and policy!='T1':
            i=p['index']
            child.A[-1,:]=0
            child.A[:,-1]=0
            child.A[-1,i]=child.A[i,-1]=1
    check(child.A,policy)
    return child,co

