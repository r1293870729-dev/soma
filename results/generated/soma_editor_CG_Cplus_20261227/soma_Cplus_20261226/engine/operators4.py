"""v0.3 B.2--B.9 with a registered one-hop neighbourhood, no hidden evaluation data."""
from common4 import *
RULE=read(ROOT/'plans/protocol.json')
OPS=('split','merge','grow','prune')
def registry(m,o):
    expected={'B','mu_c.weight','mu_c.bias','lv_c.weight','lv_c.bias','mu_r.weight','mu_r.bias','lv_r.weight','lv_r.bias','input_proj.weight','input_proj.bias'}
    expected.update(m.paths)
    assert all(getattr(m,k).shape==(len(m.cids),len(m.cids)) for k in m.paths)
    for n,seq in [('encoder',m.encoder),('decoder',m.decoder)]:
        for i,l in enumerate(seq):
            if isinstance(l,(torch.nn.Linear,torch.nn.Conv2d,torch.nn.ConvTranspose2d)):
                expected.update(n+'.'+str(i)+'.'+s for s in ['weight','bias'])
    if set(dict(m.named_parameters()))!=expected or set(o.s)!=expected or set(dict(m.named_buffers()))!={'A'}:raise ValueError('unregistered-axis')
    if set(o.history) not in (set(),{'mu','second','usage'}):raise ValueError('unregistered-moment')
    if getattr(m,'symmetric_grow',False):raise ValueError('unregistered-symmetry')
    K,D=m.B.shape;check(m.A,'T3')
    assert len(set(m.nids))==K==len(m.nids) and len(set(m.cids))==D==len(m.cids)
    assert 1<=K<=C['model']['Kmax'] and 1<=D<=C['model']['dcmax']
    assert m.next_nid>max(m.nids) and m.next_cid>max(m.cids)
    assert m.A.sum(1).max()<=C['model']['max_degree']
    assert m.input_proj.in_features==3*D+4 and m.mu_c.out_features==m.lv_c.out_features==D
    assert m.B.mean(0).abs().max()<2e-5 and float(m.B.square().sum()/K)<=100.001
    if o.history:
        assert o.history['mu'].shape==(D+4,) and o.history['second'].shape==(D+4,D+4)
        assert o.history['usage'].shape==(K,) and abs(float(o.history['usage'].sum())-1)<.0002
        assert all(torch.isfinite(z).all()for z in o.history.values())
    for n,p in m.named_parameters():
        if set(o.s[n])!={'m','v','age'}:raise ValueError('unregistered-Adam-slot')
        assert torch.isfinite(p).all() and o.s[n]['v'].min()>=0
        for i,z in o.s[n].items():assert p.shape==z.shape and (i=='age'or torch.isfinite(z).all())
    return dict(A=['node','node'],B=['node','shared'],mu_c='shared outputs',lv_c='shared outputs',
        input_projection=['shared','private','self','neighbour'],other='static explicit MLP / CNN register',
        moments=['shared+private','both shared+private axes','node usage'],adam=['m','v','age'])
def length(m):
    # Frozen conditional graph code and capacity estimator from P3; signed in the manual V.
    a=describe(m)
    return dict(**a,L=a['D']+.5*a['P']*math.log(RULE['reference_N']))
def penalty(a,b):
    return RULE['lam']*(b['L']-a['L'])/RULE['reference_N']
@torch.no_grad()
def hidden(c,r,B,A,w):
    u=A+torch.eye(len(A));v=u.sum(1).rsqrt()
    return torch.cat([c,r,w@B,w@((v[:,None]*u*v[None,:])@B)],dim=1)
def new_direction(m,z,x):
    # The derivative is w.r.t. the post-projection decoder input, not any model parameter.
    pieces=[]
    for xb,zb in zip(x.split(64),z.split(64)):
        u=zb.detach().requires_grad_(True)
        raw=m.decoder(u.reshape(len(u),*m.feature_shape)if m.feature_shape is not None else u)
        recon=raw if m.ds=='controlled'else raw.sigmoid()
        pieces.append(torch.autograd.grad((recon-xb).square().flatten(1).mean(1).sum(),u)[0].detach().cpu())
    g=torch.cat(pieces).double()
    g-=g.mean(0)
    K=g@g.T
    _,basis=torch.linalg.eigh(K)
    axis=g.T@basis[:,-1]
    if not torch.isfinite(axis).all()or axis.norm()<1.e-12:raise ValueError('degenerate-growth-direction')
    axis=axis*(1 if axis[axis.abs().argmax()]>=0 else -1)/axis.norm()
    w=m.input_proj.weight.detach().cpu()[:,:len(m.cids)]
    target=w.norm().item()/len(m.cids)
    return axis.float()*target
def evidence(model,x,proj):
    # All evidence and the decoder direction use warm data alone.
    model.zero_grad(set_to_none=True)
    dev=next(model.parameters()).device;x=x.to(dev);D=len(model.cids);K=len(model.nids)
    with torch.no_grad():
        c,_,r,_=model.encode(x);w=model.responsibilities(c)
        pred=model.decode(c,r)[0]
        err=proj((pred-x).cpu()).double()
        c,r,w=c.cpu(),r.cpu(),w.cpu();B=model.B.detach().cpu();A=model.A.cpu()
        B=B-B.mean(0);z=model.readouts(c,r,w,B,A).detach()
        weight=model.input_proj.weight.detach().cpu()
        h=model.input_proj(z.to(dev))
    def eig(u):
        u=u.double();u=u/u.sum().clamp_min(1e-12);y=err-(u@err)
        return float(torch.linalg.eigvalsh(y.T@(u[:,None]*y))[-1].clamp_min(0.))
    out=[];invalid=[]
    def put(op,key,score,**kw):
        if not math.isfinite(score):raise ValueError('nonfinite-evidence')
        out.append(dict(op=op,id=key,evidence=score,**kw))
    for i,n in enumerate(model.nids):
        if K>=C['model']['Kmax'] or A[i].sum()>=C['model']['max_degree'] or float(w[:,i].sum())<1.e-9:
            invalid.append(['split',str(n),'out-of-domain']);continue
        put('split',str(n),eig(w[:,i])*float(w[:,i].mean()),index=i)
    norm=torch.nn.functional.normalize(w.double(),dim=0)
    for i,n in enumerate(model.nids):
        for j in range(i+1,K):
            if not A[i,j]:invalid.append(['merge',f'{n}.{model.nids[j]}','out-of-domain']);continue
            put('merge',f'{n}.{model.nids[j]}',float(norm[:,i]@norm[:,j]),left=i,right=j,
                weights=[float(w[:,i].sum()),float(w[:,j].sum())])
    if K==1:invalid.append(['merge','none','out-of-domain'])
    if D<C['model']['dcmax']:
        try:
            v=new_direction(model,h,x)
            put('grow',str(model.next_cid),eig(torch.ones(len(x))),new_B_column=torch.zeros(K),direction=v)
        except ValueError as e:invalid.append(['grow',str(model.next_cid),str(e)])
    else:invalid.append(['grow',str(model.next_cid),'out-of-domain'])
    if D>1:
        for i,ident in enumerate(model.cids):
            use=[a for a in range(D)if i!=a];ca=c[:,use];b=B[:,use]
            v=torch.softmax(-(ca[:,None,:]-b[None,:,:]).square().sum(-1)/(2*C['model']['sigma_node']**2),1)
            new=model.readouts(ca,r,v,b,A,use).detach()
            keep=[j for j in range(3*D+4)if j not in (i,D+4+i,2*D+4+i)]
            impact=(z@weight.T-new@weight[:,keep].T).square().mean().sqrt().item()
            put('prune',str(ident),-impact,index=i)
    else:invalid.append(['prune','last','out-of-domain'])
    assert all(p.grad is None for p in model.parameters())
    return out,invalid
def rank(items,cdf):
    ordered=[]
    for q in items:
        r=cdf[q['op']]
        if len(r)<8:raise ValueError('rank-reference-too-small')
        u=q['evidence'];p=(1+sum(a<u for a in r)+.5*sum(a==u for a in r))/(1+len(r))
        ordered.append(dict(q,rank=p))
    return sorted(ordered,key=lambda q:(-q['rank'],OPS.index(q['op']),tuple(map(int,q['id'].split('.')))))
def guard(m,q):
    op=q['op'];K,D=m.B.shape
    ok=op in OPS
    if op=='grow':ok= D<C['model']['dcmax'] and str(m.next_cid)==q['id'] and q['new_B_column'].shape==(K,)
    if op=='prune':ok=D>1 and 0<=q['index']<D and str(m.cids[q['index']])==q['id']
    if op=='split':ok=K<C['model']['Kmax']and 0<=q['index']<K and m.A[q['index']].sum()<C['model']['max_degree']and str(m.nids[q['index']])==q['id']
    if op=='merge':
        i,j=q['left'],q['right'];ok=(0<=i<j<K and m.A[i,j] and q['id']==f'{m.nids[i]}.{m.nids[j]}'and min(q['weights'])>=0)
    if not ok:raise ValueError('out-of-domain')
@torch.no_grad()
def child(m,o,q,pair,t,legacy=False):
    guard(m,q);op=q['op'];a,b,tbl=construct(m,o,q,pair,t)
    if op=='grow' and not legacy:
        # Zero posterior mean, prior variance, a live direct column. Predictive mean at z=mu is unchanged.
        a.mu_c.weight[-1].zero_();a.mu_c.bias[-1].zero_()
        a.input_proj.weight[:,len(a.cids)-1].copy_(q['direction'])
    if op=='split':
        for name in ('m','v','age'):b.s['B'][name][-1].zero_()
        tbl['B']['new_node_zeroed']=a.nids[-1]
    # B.9: keep the projected first moment from construct; mixed coordinates lose v and age.
    # No overwrite by uncoupled old slots. New permanent ids never reuse a deleted id.
    if op in ['split','merge']:
        tbl['B']['mapping']='centered first moment, reset mixed second moment and age'
    registry(a,b)
    assert not any(v.data_ptr()==dict(m.named_parameters())[k].data_ptr()for k,v in a.named_parameters())
    assert all(b.s[k][s].data_ptr()!=o.s[k][s].data_ptr()for k in b.s for s in b.s[k])
    assert all(b.history[k].data_ptr()!=o.history[k].data_ptr()for k in b.history)
    return a,b,tbl

