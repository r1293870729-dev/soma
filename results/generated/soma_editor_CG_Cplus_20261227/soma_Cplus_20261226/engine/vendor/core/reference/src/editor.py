"""T3 controlled forks only. Node contraction, private keyed split and explicit optimizer transforms."""
from common import *
from model import SOMA,transfer,step
@torch.no_grad()
def construct(parent,opt,p,pair,t):
    cs=parent.cids.copy();ns=parent.nids.copy();A=parent.A.clone();B=parent.B.detach().clone();op=p['op']
    k,d=B.shape
    W=torch.eye(k);mass=W.clone();J=torch.eye(d)
    if op=='split':
        j=p['index'];ns.append(parent.next_nid)
        aa=torch.zeros(k+1,k+1);aa[:k,:k]=A;aa[j,-1]=aa[-1,j]=1;A=aa
        W=torch.cat([W,W[j:j+1]],0);mass=W.clone();mass[[j,k],j]=.5
        g=torch.Generator().manual_seed(seed_for('split-axis',pair,t,parent.nids[j]))
        u=torch.randn(d,generator=g);v=C['editor']['split_delta']*u/u.norm().clamp_min(1.e-8)
        B=W@B;B[j]+=v;B[-1]-=v
    elif op=='grow':
        cs.append(parent.next_cid);B=torch.cat([B,p['new_B_column'][:,None]],1)
        J=torch.cat([J,torch.zeros(1,d)],0)
    elif op=='merge':
        i,j=p['left'],p['right'];assert i<j
        wi,wj=p['weights'];rho=wi/(wi+wj) if wi+wj>0 else .5
        W[i,i]=rho;W[i,j]=1-rho;mass[i,j]=1
        keep=[a for a in range(k) if a!=j]
        W=W[keep];mass=mass[keep];B=W@B
        A=(mass@A@mass.T>0).float();A.fill_diagonal_(0)
        ns=[ns[a] for a in keep]
    elif op=='prune':
        keep=[a for a in range(d) if a!=p['index']];J=J[keep];B=B[:,keep];cs=[cs[a] for a in keep]
    else:raise ValueError(op)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed_for('candidate-init',pair,t,op,p.get('index',-1)))
        child=SOMA(parent.ds,cs,ns,A,family=parent.family)
        if op=='grow':
            for name in child.paths:
                w=getattr(child,name)
                w[-1,:].zero_();w[:,-1].zero_();w[-1,-1]=1.
    co,mapping=transfer(parent,child,opt)
    child.B.copy_(B);child.project()
    # B is centered by parameterization; if node count changes transform both axes.
    # For an unchanged set of centered old columns, J alone preserves retained coordinates.
    scale=min(1.,10*math.sqrt(len(ns))/max(float((B-B.mean(0)).norm()),1e-30))
    L=W-W.mean(0) if op in ('split','merge') else W
    L=scale*L
    old=opt.s['B'];new=co.s['B']
    new['m'].copy_(L@old['m']@J.T)
    new['v'].copy_(L.square()@old['v']@J.square().T)
    new['age'].zero_()
    mixed=0
    for i,l in enumerate(L):
        ix=torch.where(l.abs()>1e-8)[0]
        if len(ix)>1:
            new['v'][i].zero_();mixed+=1
        elif len(ix)==1:
            new['age'][i].copy_((J@old['age'][int(ix[0])].float()).long())
    mapping['B'].update(mixed_reset_rows=mixed)
    if opt.history:
        M=torch.block_diag(J,torch.eye(4))
        co.history=dict(mu=M@opt.history['mu'],second=M@opt.history['second']@M.T,usage=mass@opt.history['usage'])
        assert abs(float(co.history['usage'].sum())-1)<1.e-4
    if op=='split':child.next_nid+=1
    if op=='grow':
        child.next_cid+=1;new=len(cs)-1;g=torch.Generator().manual_seed(seed_for('new-coordinate',pair,t,cs[-1]))
        child.mu_c.weight[new].normal_(0,C['editor']['grow_mu_sd'],generator=g);child.mu_c.bias[new]=0
        child.lv_c.weight[new].zero_();child.lv_c.bias[new]=math.log(.1**2)
        tags=child.labels()['input_proj.weight'][1]
        for tag in ['c:'+str(cs[-1]),'s0:'+str(cs[-1]),'s1:'+str(cs[-1])]:child.input_proj.weight[:,tags.index(tag)]=0
    return child,co,mapping

def warm(m,o,x,pair,t):
    for j in range(C['editor']['warm_steps']):
        ix=np.random.default_rng(seed_for('warm-order',pair,t,j)).integers(0,len(x),C['editor']['warm_batch'])
        step(m,o,x[ix],pair,'warm:'+str(t),j,force=True)

