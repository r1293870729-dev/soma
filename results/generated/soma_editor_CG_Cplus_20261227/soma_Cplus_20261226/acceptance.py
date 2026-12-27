"""C+ adds a bounded tolerance to C. No stage, signal, BA, labels or method as inputs."""
import math,statistics

def rank_score(x):
    return x['repr']['delta'] - x['repr']['se']

def choose(nomination):
    return max(nomination,key=lambda k:rank_score(nomination[k]),default=None)

def assess(ranking,confirm,cost,base,edited,dim,sigma):
    # 8 equal blocks of 32 examples, all evaluated with paired sampling noise.
    assert len(base['blocks'])==8 and base['mse']>=0 and edited['mse']>=0
    assert dim>0 and sigma>0
    a=rank_score(ranking)
    b=rank_score(confirm)
    r=max(0.,min(1.,a,b))
    scale=dim/(2*sigma**2)
    energy=scale*base['mse']
    mse_cost=scale*(edited['mse']-base['mse'])
    block_scale=statistics.stdev(base['blocks'])/math.sqrt(len(base['blocks']))
    # Both risks are evaluated in nats per example. The two limits are not added.
    budget=min(block_scale,r*energy)
    fit=confirm['J']['delta']-cost+confirm['J']['se']
    if not all(math.isfinite(z) for z in (a,b,cost,fit,energy,block_scale,mse_cost,budget)):
        raise FloatingPointError('nonfinite C+ input')
    classic=(b>0 and fit>=0)
    rescued=(not classic and r>0 and fit+budget>=0 and mse_cost<=budget)
    why=('original' if classic else 'bounded' if rescued else 'representation' if b<=0
         else 'not_replicated' if r<=0 else 'J_limit' if fit+budget<0 else 'MSE_limit')
    return dict(C=classic,Cplus=classic or rescued,rescued=rescued,reason=why,rank=a,check=b,
                fraction=r,energy=energy,se_null=block_scale,budget=budget,margin_C=fit,
                margin_plus=fit+budget,mse_cost=mse_cost,base_mse=base['mse'],edit_mse=edited['mse'],P3=cost)
