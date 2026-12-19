"""Raw evidence copied from reference/src/editor.py. Stop before the old count penalty."""
from design import C, torch, objective, noise

@torch.no_grad()
def raw_proposals(m,x,proj,pair,t):
 n=min(len(x),C['editor']['evidence_rows']);x=x[:n];_,_,hat=objective(m,x,noise(m,pair,'proposal-evidence',t,n));res=proj(x-hat).double();mc,_,mr,_=m.encode(x);mu=mc.double();w=m.responsibilities(mc).double();b=m.B.detach();k=len(m.nids);d=len(m.cids);items=[]
 def principal(v,weight=None):
  if weight is None:weight=torch.ones(len(v),dtype=v.dtype)
  weight=weight/weight.sum().clamp_min(1e-12);c=v-(weight[:,None]*v).sum(0);co=(c*weight[:,None]).T@c;ev,U=torch.linalg.eigh(co);return U[:,-1]
 c=res-res.mean(0);cov=c.T@c/max(len(res)-1,1);ev,U=torch.linalg.eigh(cov);rank=min(C['editor']['proposal_rank'],len(ev));inv=(U[:,-rank:]*ev[-rank:].clamp_min(C['editor']['epsilon']).reciprocal()[None,:])@U[:,-rank:].T
 # Same frozen projected coordinates for all policies; central differences avoid
 # materializing a12288x12288 pixel covariance or per-pixel reverse Jacobians.
 delta=C['editor']['finite_difference'];base=mc.mean(0,keepdim=True);side=mr.mean(0,keepdim=True);cc=base.repeat(2*d,1)
 for j in range(d):cc[2*j,j]+=delta;cc[2*j+1,j]-=delta
 decoded,_=m.decode(cc,side.repeat(2*d,1));features=proj(decoded).double();J=torch.stack([(features[2*j]-features[2*j+1])/(2*delta) for j in range(d)],1)
 if k<C['model']['Kmax']:
  for j in range(k):
   if float(w[:,j].sum())<=1e-10:continue
   direction=principal(res,w[:,j]);latent=principal(mu,w[:,j]).float();center=(mc*w[:,j:j+1].float()).sum(0)/w[:,j].sum().float();items.append(dict(op='split',index=j,direction=direction,latent_direction=latent,center=center))
 if k>1:
  for i in range(k):
   for j in range(i+1,k):
    wi,wj=w[:,i].sum(),w[:,j].sum()
    if min(float(wi),float(wj))<=1e-10:continue
    v=(res*w[:,i:i+1]).sum(0)/wi-(res*w[:,j:j+1]).sum(0)/wj
    if float(v.norm())>1e-12:items.append(dict(op='merge',left=i,right=j,direction=v/v.norm(),weights=[float(wi),float(wj)]))
 if d<C['model']['dcmax']:
  direction=principal(res);uu,ss,_=torch.linalg.svd(J,full_matrices=False);basis=uu[:,ss>1e-8]
  if basis.shape[1]:
   adjusted=direction-basis@(basis.T@direction)
   if float(adjusted.norm())>1e-12:direction=adjusted/adjusted.norm()
  row=(w*(res@direction)[:,None]).sum(0)/w.sum(0).clamp_min(1e-8);items.append(dict(op='grow',direction=direction,new_B_column=row.float()))
 if d>1:
  for j in range(d):items.append(dict(op='prune',index=j,direction=J[:,j]/J[:,j].norm().clamp_min(1e-12)))
 for p in items:
  ev=float(p['direction']@inv@p['direction'])
  p['evidence']=ev
 return items
