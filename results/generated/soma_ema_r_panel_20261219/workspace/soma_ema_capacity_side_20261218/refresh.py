"""Exploratory endpoint recalibration on an independent, time-balanced unlabeled reservoir."""
from trial import *
from capacity import delta
def reservoir(d,model):
    # The simulator needs its own phase to emit data; selection receives no phase.
    ts=[1+(3000*(2*i+1))//64 for i in range(32)]
    assert max(ts)<3000
    seen=set()
    def role(tag):
        batches=[]
        for pos in ts:
            x=d.gen.role(d.seed,'refresh-'+tag+'-'+str(pos),d.phase(pos),16)
            assert not seen.intersection(x['ids'])
            seen.update(x['ids'])
            batches.append(torch.from_numpy(x['x']))
        arr=torch.cat(batches)
        return (*features(model,arr),arr.double())
    return role('fit'),role('check')
def refresh(old,fit_bank):
    h,z,p,x=fit_bank
    codes=old.code(h,z)
    d=torch.cat([torch.ones_like(z[:,:1]),codes],1)
    sol=torch.linalg.pinv(d)@(x-p)
    nz=z.shape[1]+1
    return Head('grow' if old.rank else 'refit',old.rank,sol[:nz].contiguous(),old.W if old.rank else h[:1].T[:,:0],sol[nz:].contiguous(),old.offset if old.rank else h[0,:0])
def keep_decision(before,after,verify):
    gain,se=delta(before.loss(verify),after.loss(verify))
    return bool(gain>2*se),gain,se
def maintenance(hd,warm,test):
    base=Head('base',0)
    short=refresh(base,warm)
    ref_gate=keep_decision(base,short,test)
    fallback=short if ref_gate[0] else base
    stats=dict(refit=ref_gate)
    if hd.kind=='base':return base,base,stats
    if not hd.rank:return fallback,fallback,stats
    deep=refresh(hd,warm)
    stats['vs_base']=keep_decision(base,deep,test)
    stats['vs_refit']=keep_decision(short,deep,test)
    passed=stats['vs_base'][0] and stats['vs_refit'][0]
    return (deep if passed else fallback),fallback,stats
def main():
    stamp=prepare()
    sign=dict(first=stamp,config=sha(HERE/'refresh_spec.json'),script=sha(__file__))
    lock=HERE/'refresh_lock.json'
    if not lock.exists():common.save(lock,sign)
    assert common.read(lock)==sign
    for s in seeds:
        for f in gens:
            out=paths(f,s)
            if not (out/'decisions.json').is_file():continue
            if (out/'refresh.json').is_file():
                assert common.read(out/'refresh.json')['lock']==sha(lock)
                continue
            info,data,raw=readheads(f,s,stamp)
            d=stream(f,s);m=get_model(f,s,3000)
            warm,test=reservoir(d,m)
            chosen=[];live={}
            for delay,arm in itertools.product(delays,arms):
                head0=active(raw,info['schedule'],delay,arm,3000)
                head1,comparison,gate=maintenance(head0,warm,test)
                assert head1.rank in (0,head0.rank)
                if head1.rank:assert torch.equal(head1.W,head0.W) and torch.equal(head1.offset,head0.offset)
                chosen.append((delay,arm,head0,head1,comparison,gate))
                live[f'{delay}_{arm}']=head1.pack()
            common.checkpoint(out/'decoder.pt',live)
            held=[d.valid(j) for j in range(3)]
            vals=[(*features(m,x),x.double()) for x in held]
            def at(hd):
                return [float((hd.decode(p,hd.code(h,z))-x).square().mean()) for h,z,p,x in vals]
            records=[]
            for delay,arm,old,new,flat,stats in chosen:
                records.append(dict(delay=delay,arm=arm,before=old.rank,after=new.rank,
                    new_kind=new.kind,gate=stats,mse_new=at(new),mse_reuse=at(flat),
                    mse_old=at(old),mse_base=at(Head('base',0))))
            common.save(out/'refresh.json',dict(seed=s,family=f,lock=sha(lock),
                    record=records,model=sha(out/'decoder.pt'),prior=sha(out/'decisions.json')))
            print('checked',s,f,flush=True)
if __name__=='__main__':main()
