"""Equal-capacity sensitivity, scorer independent of deployed decoder."""
from trial import *
from refresh import maintenance,reservoir
def control_trial(f,s,stamp,lock):
    out=paths(f,s)
    if (out/'width.json').exists():
        assert common.read(out/'width.json')['lock']==lock
        return
    info,log,raw=readheads(f,s,stamp)
    ag=info['schedule']
    d=stream(f,s);m=get_model(f,s,3000)
    h=m.mu_c.in_features
    generator=torch.Generator().manual_seed(common.seed_for('fixed-readout-v1',f,s))
    u=torch.linalg.qr(torch.randn((h,8),generator=generator,dtype=torch.double),mode='reduced').Q
    zero=torch.zeros(8,dtype=torch.double)
    fixed=Head('grow',8,None,u,None,zero)
    choices=[('projection',-1,0,fixed)]
    latest={}
    for delay,arm in itertools.product(delays,arms):
        events=ag[str(delay)][arm]
        if not events:
            choices.append((arm,delay,0,Head('base',0)))
            continue
        t=events[-1]
        if t not in latest:
            candidate=get_model(f,s,t)
            w,_,_=grab(d,candidate,t)
            final=fit(candidate,w)[-1]
            assert final.rank==8
            latest[t]=final
        choices.append((arm,delay,t,latest[t]))
    supervised_cache={}
    results=common.read(out/'scores.json')
    assert results['stamp']==stamp and results['decisions']==sha(out/'decisions.json')
    for r in results['all_results']:
        if r['stage']!='terminal':continue
        old=active(raw,ag,r['delay'],r['arm'],3000)
        supervised_cache[digest([old.W,old.offset])]=r['tasks']
    bags={i:d.probe(i) for i in range(4)}
    views={i:{r:features(m,bags[i][r]['x']) for r in st.ROLES} for i in range(4)}
    calib=reservoir(d,m)
    values=[(features(m,x),x.double()) for x in [d.valid(j) for j in range(3)]]
    records=[]
    for arm,delay,t,hd in choices:
        chosen,_,_=maintenance(hd,*calib)
        mse=fmean(float((chosen.decode(p,chosen.code(h,z))-x).square().mean()) for (h,z,p),x in values)
        key=digest([hd.W,hd.offset])
        if key not in supervised_cache:
            scores={}
            for name,j,col,n in d.defs:
                i=3 if name=='S3_branch' else j
                feat={r:hd.code(*views[i][r][:2]) for r in st.ROLES}
                scores[name]=head(feat,bags[i],col,n)['BA']
            supervised_cache[key]=scores
        scores=supervised_cache[key]
        records.append(dict(seed=s,source=f,arm=arm,delay=delay,step=t,k=hd.rank,
                     BA=fmean(scores.values()),tasks=scores,mse=mse,decoder_rank=chosen.rank))
    common.save(out/'width.json',dict(lock=lock,original=sha(out/'scores.json'),records=records))
def run_width(wait=False):
    stamp=prepare()
    config=dict(primary=stamp,extra=sha(HERE/'equal_width_plan.json'),program=sha(__file__),refresh=sha(HERE/'refresh.py'))
    path=HERE/'width_lock.json'
    if not path.exists():common.save(path,config)
    assert common.read(path)==config
    for s in seeds:
        for f in gens:
            if wait:
                start=time.monotonic()
                while not (paths(f,s)/'scores.json').exists():
                    if time.monotonic()-start>230:raise TimeoutError('missing scores')
                    time.sleep(3)
            control_trial(f,s,stamp,sha(path))
            print(time.strftime('%H:%M:%S'),f,s,'fixed width complete',flush=True)
if __name__=='__main__':run_width('wait' in sys.argv)
