from common import *
from legacy_signal import RestoredAbsoluteMPSignal
class Projection:
 def __init__(self,ds,seed):
  dim=math.prod(C['datasets'][ds]['shape']);self.matrix=torch.eye(64) if ds=='controlled' else torch.randn(dim,64,generator=torch.Generator().manual_seed(seed_for('pixel-projection',ds,seed)))/8.;self.sha256=digest(self.matrix)
 def __call__(self,x):return x.detach().flatten(1)@self.matrix
class Observer:
 def __init__(self,proj):self.proj=proj;self.ema=RestoredAbsoluteMPSignal(**C['EMA'])
 @torch.no_grad()
 def update(self,residual):
  rng=torch.get_rng_state().clone();z=self.proj(residual);v,log=self.ema.differentiable_window_signal(z);ready=log.baseline_ready and log.window_ready;self.ema.update_baseline(z);self.ema.update_window(z)
  out=dict(ema_R=math.log(max(log.lambda_max,1e-12)/log.lambda_edge) if ready else None,ema_Xi=float(v) if ready else None,lambda_max=log.lambda_max if ready else None,MP_edge=log.lambda_edge if ready else None)
  if not torch.equal(rng,torch.get_rng_state()) or any(v is not None and not math.isfinite(v) for v in out.values()):raise RuntimeError('Invalid readonly EMA observation')
  return out
 def pack(self):
  s=self.ema;return dict(mu=s.mu,cov=s.cov,window=torch.stack(list(s._window)) if s._window else None,warmup=list(s._warmup_features),projection_sha256=self.proj.sha256)
 def load(self,p):
  if p['projection_sha256']!=self.proj.sha256:raise RuntimeError('Projection changed')
  self.ema.mu=copy.deepcopy(p['mu']);self.ema.cov=copy.deepcopy(p['cov']);self.ema._window.clear()
  if p['window'] is not None:self.ema._window.extend(p['window'].unbind())
  self.ema._warmup_features=copy.deepcopy(p['warmup'])
 def clear_window(self):self.ema._window.clear()
