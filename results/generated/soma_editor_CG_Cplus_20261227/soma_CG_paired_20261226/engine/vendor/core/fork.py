"""Blind inspection at a supplied parent state; the scorer never receives class labels."""
from protocol import *
from train import path
from topology import describe,change,proposals,ranked,unscaled,evaluate_gate
from probes import fit_head
from statistics import mean
def restore(d,t):
    m,o=load_pair(path(d,t))
    assert o.updates==t
    assert digest(pack_pair(m,o))==trace(d)[t-1]['snapshot']
    return m,o
def trace(d):
    if not hasattr(d,'rows'):d.rows=read(d.dest/'trace.json')
    return d.rows
def rank_support(d):
    assert d.seed==STABLE[0]
    refs={'split':[],'grow':[]}
    for t in range(550,1701,50):
        m,o=restore(d,t);p=proposals(m,d.bank(t)['warm']['x'],d.proj,d.name,t)
        assert set(p)==set(refs)
        for op,z in p.items():refs[op].append(z['evidence'])
    save(HERE/'checks/rank.json',refs)
    return refs
@torch.no_grad()
def score(m,x,pair,t,role):
    """Four MC draws per example. Accumulate complete block statistics in float64 on CPU."""
    model=SOMA.unpack(m.pack()).to(DEVICE)
    assert len(x)==512
    c,lc,r,lr=[torch.cat(v)for v in zip(*(model.encode(batch.to(DEVICE))for batch in x.split(128)))]
    eps=noise(m,pair,'block-'+role,t,4*len(x)).to(DEVICE);n=c.shape[1]
    cc=c.repeat(4,1)+(.5*lc).exp().repeat(4,1)*eps[:,:n]
    rr=r.repeat(4,1)+(.5*lr).exp().repeat(4,1)*eps[:,n:]
    pred=torch.cat([model.decode(c0,r0)[0].cpu() for c0,r0 in zip(cc.split(128),rr.split(128))])
    mse=float((pred.view(4,*x.shape)-x.unsqueeze(0)).double().square().mean())
    mc,lc,mr,lr,cs=[z.cpu().double() for z in [c,lc,r,lr,cc]]
    B=m.B.detach().double();p=C['model']
    kl=float(kl_to_structured_prior(cs,mc.repeat(4,1),lc.repeat(4,1),mr.repeat(4,1),lr.repeat(4,1),B,p['sigma_node'],1.))
    w=torch.softmax(-(cs[:,None,:]-(B-B.mean(0))[None,:,:]).square().sum(-1)/(2*p['sigma_node']**2),1)
    sep,use=regularize(mc,mr,w.view(4,len(x),-1).mean(0))
    aux=float(p['sep']*sep+p['use']*use)
    rec=3072*(.5*mse/p['sigma']**2+math.log(p['sigma']*math.sqrt(2*math.pi)))
    raw=rec+p['beta_kl']*kl+aux
    assert math.isfinite(raw)
    return dict(raw=raw,rec=rec,mse=mse,kl=kl,aux=aux)
def rehearse(m,o,w,pair,t):
    worker=Train(m,o);vals=[];idx=[]
    for j in range(20):
        ix=np.random.default_rng(seed_for('warm-order',pair,t,j)).integers(0,len(w),64)
        idx.extend(ix.tolist())
        vals.append(worker.update(w[ix].to(DEVICE),pair,j,'warm:'+str(t)))
    values(torch.stack(vals))
    mm,oo=worker.snapshot();assert oo.updates==t+20
    return mm,oo,digest(idx)
def forkpath(d,t,op):return d.dest/'forks'/f'{t}_{op}.pt'
def choose(row,lam):
    return next((k for k in row['order'] if row['candidates'][k]['gain']>lam*row['candidates'][k]['unit_cost']),None)
def inspect(d,t,cdf):
    dest=d.dest/'decisions'/f'{t}.json'
    if dest.exists():return read(dest)
    m,o=restore(d,t);state=digest(pack_pair(m,o));rng=torch.get_rng_state().clone()
    banks=d.bank(t);w,e,a=[banks[k]['x'] for k in ('warm','eval','audit')]
    best=proposals(m,w,d.proj,d.name,t)
    order=ranked(best,cdf,'T3')
    assert {v['op']for v in order}=={'grow','split'}
    old=describe(m);pre=score(m,e,d.name,t,'eval')
    null,no,warm=rehearse(*copy_pair(m,o),w,d.name,t)
    ns=score(null,e,d.name,t,'eval')
    result=dict(t=t,seed=d.seed,snapshot=state,order=[v['op']for v in order],pre=pre,null=ns,
        warm_hash=warm,bank={k:{'hash':digest(v['ids']),'arrived':max(v['arrivals']),'unique':len(set(v['ids']))} for k,v in banks.items()},
        old=old,candidates={},updates=60)
    pairs={'null':(null,no)}
    for p in order:
        op=p['op'];cm,co=change(m,o,p,d.name,t,'T3')
        child,opt,idx=rehearse(cm,co,w,d.name,t)
        assert idx==warm
        cs=score(child,e,d.name,t,'eval');after=describe(child)
        z=dict(score=cs,new=after,rank=p['percentile'],raw_evidence=p['evidence'],
            vs_pre=pre['raw']-cs['raw'],vs_null=ns['raw']-cs['raw'],
            gain=min(pre['raw'],ns['raw'])-cs['raw'],unit_cost=unscaled(old,after))
        z.update(evaluate_gate(z,1.,0.));result['candidates'][op]=z;pairs[op]=(child,opt)
    result['selection']={str(l):choose(result,l)for l in LAM}
    result['selected_ops']=sorted({k for k in result['selection'].values() if k})
    needed=list(result['selected_ops'])
    if not d.stable and t in (1010,2010):needed=['split','grow']
    if needed:
        ns['audit']=score(null,a,d.name,t,'audit')['raw']
        for k in needed:
            z=result['candidates'][k];z['audit_gain']=ns['audit']-score(pairs[k][0],a,d.name,t,'audit')['raw']
        if not d.stable:
            for k in needed+['null']:
                pack=pack_pair(*pairs[k]);checkpoint(forkpath(d,t,k),pack)
                result.setdefault('fork_hashes',{})[k]=digest(pack)
    assert digest(pack_pair(m,o))==state and torch.equal(rng,torch.get_rng_state())
    save(dest,result)
    return result

@torch.no_grad()
def features(m,x,dim=None):
    means=[]
    for k in x.split(128):
        c,_,r,_=m.encode(k.to(DEVICE))
        means.append(torch.cat([c[:,:dim],r],1).cpu().double())
    return torch.cat(means)
def probe(d,m,t,also_common=False):
    """Independent heads. Training data only for scaling, probe validation for L2."""
    mm=SOMA.unpack(m.pack()).to(DEVICE);result={}
    for s in range(d.stage(t)+1):
        x=torch.cat([d.block(s,key)for key in C['probe_roles']])
        y={key:torch.from_numpy(d.a.labels[d.ids(s,key),0].astype('int64')) for key in C['probe_roles']}
        f=features(mm,x);task={}
        for kind,feats in [('all',f)]+([('original_only',f[:,[0,2,3,4,5]])] if also_common and len(m.cids)==2 else []):
            res,_=fit_head(dict(zip(C['probe_roles'],feats.split([512,256,512]))),y,list(range(10)),C['probe_head'])
            task[kind]=dict(BA=res['balanced_accuracy'],acc=res['accuracy'],l2=res['selected_l2'])
        with torch.no_grad():
            mses=[]
            for v in d.block(s,'validation').split(128):
                v=v.to(DEVICE);c,_,r,_=mm.encode(v)
                mses.append((mm.decode(c,r)[0]-v).square().mean())
            task['validation_mse']=float(torch.stack(mses).mean())
        result[SOURCES[s]]=task
    return result
def parent_eval(d):
    q=d.dest/'probes.json';out=read(q)
    for t in range(100,3001,100):
        if str(t) not in out:
            m,o=restore(d,t);out[str(t)]=probe(d,m,t)
            save(q,out)
    return out
def selected_times(d):
    sch=read(d.dest/'schedule.json')
    if d.stable:
        return sorted({t for ls in sch['requests'].values() for t in ls}|{600,900,1200,1500})
    return sorted({t for ls in sch['first'].values() for t in ls if t}|{1010,2010})
def wait_for(d):
    while not (d.dest/'done.json').exists():time.sleep(4)
    assert read(d.dest/'done.json')['hash']==sha(d.dest/'trace.json')
def work():
    freeze();a=assets();part=partition(a)
    d=Data(a,part,STABLE[0]);wait_for(d)
    cdf=rank_support(d)
    for u in [STABLE[1]]+SEEDS:
        d=Data(a,part,u);wait_for(d);times=selected_times(d)
        print('start',u,times,flush=True)
        for t in times:
            z=inspect(d,t,cdf)
            print(u,t,z['selection'],[round(v['gain'],3) for v in z['candidates'].values()],flush=True)
        if not d.stable:parent_eval(d)
        save(d.dest/'reviewed.json',dict(times=times,checks=len(times)))
        print('done',u,flush=True)
if __name__=='__main__':work()

