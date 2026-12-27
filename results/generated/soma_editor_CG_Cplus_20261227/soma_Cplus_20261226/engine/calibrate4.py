from inspection import *
from clock4 import *
from parents import lock
from collections import defaultdict
def signature():
    return {**lock(),**{i:sha(ROOT/i)for i in ['clock4.py','operators4.py','inspection.py','calibrate4.py','plans/protocol.json']}}
def confirm(f):
    for name,h in signature().items():assert sha(ROOT/name)==h
    return ROOT/'plans'/('thresholds_'+f+'.json')
def run(f):
    done=confirm(f)
    if done.exists():
        assert read(done)['signature']==signature();return
    assert read(ROOT/'tests'/(f+'.json'))['measure']['new_mu_rec_gradient']>0
    fit=Source(f,P['fit']);cover=Source(f,P['cover'])
    for d in (fit,cover):
        assert read(d.folder/'ready.json')['lock']==lock()
    points=list(range(600,1301,100))
    cdf=defaultdict(list)
    for t in points:
        for q in snapshot_evidence(fit,t):cdf[q['op']].append(q['evidence'])
    assert all(len(cdf[i])>=8 for i in OPS)
    cut=threshold(read(fit.folder/'ready.json')['grid'])
    info={};delta=0.
    for d in (fit,cover):
        case=read(d.folder/'ready.json')
        diag=policy(case['grid'],cut,f,d.seed)
        st=epoch_clock()
        tests=[]
        for t in points:
            name=d.folder/f'forced_{t}.json'
            if name.exists():
                result=read(name)
                assert result['signature']==signature() and result['delta']==delta
            else:
                result,_,xx=transaction(d,t,cdf,delta,stress=d is fit)
                del xx,_
                result['signature']=signature();save(name,result)
            tests.append(result)
            if t in (600,1000,1300):print(d.name,t,'cost',round(epoch_clock()-st,1),flush=True)
        best=[max(y['net'] for y in x['attempted']) for x in tests]
        if d is fit:
            delta=max(0,qtile(best,.95))
        info[d.kind]=dict(best=best,n=len(tests),pass_count=sum(y>delta for y in best),
            diagnostics=len(diag['trace']),eligible=len(diag['eligible']),counts={a:len(q)for a,q in diag['requests'].items()},
            gradient=gradinfo(case,cut),steps=sum(v['updates']for v in tests),cover=case['ref']['cover'])
    # A failed warm-up never writes to the parent; every candidate starts with a new copy.
    saved=sha(fit.folder/'scratch/600.pt');rng=torch.get_rng_state().clone()
    try:transaction(fit,600,cdf,delta,fault=True)
    except FloatingPointError as exc:assert str(exc)=='fault-after-null'
    else:raise ValueError('fault injection did not reach post-null hook')
    assert sha(fit.folder/'scratch/600.pt')==saved and torch.equal(torch.get_rng_state(),rng)
    save(done,dict(f=f,signature=signature(),delta=delta,cut=cut,cdf=cdf,report=info,post_null_rollback=True))
    print('CALIBRATED',f,delta,info['cover']['pass_count'],flush=True)
if __name__=='__main__':
    for f in P['families']:
        if sys.argv[1] not in ('cpu'if family(f)=='controlled'else'gpu',f):continue
        for s in (P['fit'],P['cover']):
            while not (ROOT/'runs'/label(f,s)/'ready.json').exists():
                if (ROOT/'logs'/(label(f,s)+'.error.json')).exists():raise RuntimeError('parent failed')
                time.sleep(10)
        run(f)

