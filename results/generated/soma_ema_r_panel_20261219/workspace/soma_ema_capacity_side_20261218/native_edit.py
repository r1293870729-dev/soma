"""SOMA K=1 Grow replacement, including a no-edit and an equal-step alternative.
The live operator accepts the original trainer. The independent snapshot trial
does not have historical optimizer buffers and cold-starts all candidates equally.
"""
from parents import *
from run9 import warm_rate,predict,eval_loss
from model import Adam
from editor import construct
from topology import describe,unscaled
from capacity import CONFIG
from statistics import fmean,stdev
def directions(m,x,rank):
    """Find encoder contrasts that predict a decoder correction beyond old codes."""
    assert m.ds=='controlled' and len(m.nids)==1
    with torch.no_grad():
        h=m.encoder(x)
        c,_,r,_=m.encode(x)
        zeros=torch.zeros_like(c)
        old=m.input_proj(torch.cat([c,r,zeros,zeros],1))
    old=old.detach().requires_grad_(True)
    loss=.5*(m.decoder(old)-x).square().sum()
    target=-torch.autograd.grad(loss,old)[0].double()
    z=torch.cat((c,r),1).double()
    z1=torch.cat((torch.ones_like(z[:,:1]),z),1)
    H=h.double()
    b=torch.linalg.pinv(z1)@H
    F=H-z1@b
    # Directions use warm inputs only. All added decoder columns initially equal zero.
    gram=F.T@F
    ridge=(gram.trace()/len(gram)).clamp_min(1.e-12)
    W=torch.linalg.solve(gram+ridge*torch.eye(len(gram),dtype=gram.dtype),F.T@target)
    _,s,vh=torch.linalg.svd(F@W,full_matrices=False)
    rank=min(rank,int((s>1.e-10).sum()))
    with torch.no_grad():
        weights=torch.cat([m.mu_c.weight,m.mu_r.weight]).double().T
        bias=torch.cat([m.mu_c.bias,m.mu_r.bias]).double()
        u=W@vh[:rank].T
        scale=st.C['model']['sigma_node']/(F@u).std(0,unbiased=False).clamp_min(1.e-8)
        return ((u-weights@(b[1:]@u))*scale).T.float(),(-((b[0]+bias@b[1:])@u)*scale).float()
def propose(parent,opt,slot,pair,k,axes):
    m,o=design.copy_pair(parent,opt);dc=len(parent.cids)
    for j in range(k):
        m,o,_=construct(m,o,dict(op='grow',new_B_column=torch.zeros(1)),pair,slot)
        if axes is not None:
            with torch.no_grad():
                m.mu_c.weight[dc+j].copy_(axes[0][j]);m.mu_c.bias[dc+j].copy_(axes[1][j])
    return m,o
def score(candidate,arr,pair,slot):
    # Identical draws for old coordinates, paired within each evaluation block.
    return [eval_loss(candidate.m,x,pair,f'{slot}-native-{j}')['J'] for j,x in enumerate(arr.split(64))]
def advantage(old,new,fee):
    d=[u-v-fee for u,v in zip(old,new)]
    return [fmean(d),stdev(d)/math.sqrt(len(d))]
def win(x):
    return x[0]>2*x[1]
def edit(d,tr,t,slot):
    """Choose on 256 held-out observations, then independently confirm on 256.
    No reads of probe data, task labels, or known switch times. Caller keeps
    the returned trainer and advances the data clock, not the Adam step count.
    """
    parent,opt=tr.snapshot()
    assert parent.ds=='controlled' and len(parent.nids)==1 and design.DEVICE=='cpu'
    bank=d.bank(t)
    x=bank['candidate-warm']['x'];y=bank['candidate-eval']['x']
    assert len(set(bank['candidate-eval']['ids']))==512 and len(x)==len(y)==512
    cap=min(4,st.C['model']['dcmax']-len(parent.cids))
    axes=directions(parent,x,cap)
    specs=[('same',0,None)]
    if cap:specs.append(('standard1',1,None))
    specs += [('directed'+str(k),k,axes) for k in (1,2,4) if k<=len(axes[1])]
    states={'before':tr};fees={'before':0.};dims={'before':0}
    base=describe(parent)
    for tag,k,ax in specs:
        child,co=propose(parent,opt,slot,d.name,k,ax)
        assert len(child.cids)==len(parent.cids)+k
        err=(predict(child,x[:32])-predict(parent,x[:32])).abs().max().item()
        assert err<1.e-5
        states[tag]=Train(child,co)
        fees[tag]=CONFIG['coefficient']*unscaled(base,describe(child))
        assert (fees[tag]>0)==(k>0)
        dims[tag]=k
    with warm_rate():
        for j in range(20):
            ix=np.random.default_rng(common.seed_for('same-warm',d.name,slot,j)).integers(0,512,64)
            w=x[ix]
            for name,k,_ in specs:
                train=states[name]
                design.values(train.update(w,d.name,j,'warm-slot-'+str(slot)))
    assert all(states[n].steps==tr.steps+20 for n,k,_ in specs)
    fit={name:score(q,y[:256],d.name,str(slot)+'-select') for name,q in states.items()}
    best=min(fit,key=lambda name:fmean(fit[name])+fees[name])
    close=[]
    for name in fit:
        gap,se=advantage(fit[name],fit[best],fees[best]-fees[name])
        if gap<=se:close.append(name)
    choice=min(close,key=lambda r:(dims[r],fmean(fit[r])+fees[r]))
    names=list(dict.fromkeys(['before','same',choice]))
    check={name:score(states[name],y[256:],d.name,str(slot)+'-confirm') for name in names}
    warmed=advantage(check['before'],check['same'],0.)
    fallback='same' if win(warmed) else 'before'
    gaps={k:advantage(check[k],check[choice],fees[choice]) for k in ('before','same')}
    final=choice if dims[choice] and all(win(g) for g in gaps.values()) else fallback
    return states[final],states,dict(t=t,selected=choice,keep=final,extra=dims[final],
         warm_blocks=len(specs)*20,fees=fees,fit=fit,confirm=check,confirm_gaps=gaps,refit=warmed)
def test():
    # All matches are at the requested time on a common, continually trained parent.
    path=HERE/'native_lock.json'
    lock=dict(script=sha(__file__),base=sha(HERE/'locked.json'),rule='up100',
      population=seeds,mode='Independent one-request intervention, slot-specific warm and evaluation RNG; optimizer reset on all arms. No propagation.',
      endpoint='Held-out MSE on the next 128 available rows 20 steps after the request; paired comparison to status quo and equal-compute continuation.')
    if not path.exists():common.save(path,lock)
    assert common.read(path)==lock
    for s in seeds:
        for f in gens:
            out=HERE/'native'/(f+'_'+str(s)+'.json')
            if out.exists():
                assert common.read(out)['lock']==sha(path)
                continue
            info=common.read(folder(f,s)/'manifest.json')
            if not info:continue
            d=stream(f,s);records=[];seen={}
            for a in arms:
                for i,t in enumerate(info['schedule']['100'][a],1):
                    if (t,i) not in seen:
                        m=get_model(f,s,t)
                        tr=Train(m,Adam(m))
                        h=digest(tr.m.pack())
                        q,states,detail=edit(d,tr,t,i)
                        assert digest(tr.m.pack())==h
                        # This unseen future block is strictly post-decision.
                        x=torch.from_numpy(d.gen.role(s,'native-audit:'+str(t+20),d.phase(t+20),128)['x'])
                        detail['mse']={k:float((predict(v.m,x)-x).square().mean()) for k,v in states.items()}
                        assert q is states[detail['keep']]
                        seen[t,i]=detail
                    records.append(dict(arm=a,index=i,**seen[t,i]))
            common.save(out,dict(lock=sha(path),source=f,seed=s,events=records))
            print(time.strftime('%H:%M:%S'),f,s,'native replay checked',flush=True)
if __name__=='__main__':test()
