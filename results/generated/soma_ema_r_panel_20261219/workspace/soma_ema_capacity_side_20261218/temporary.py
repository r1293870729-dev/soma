"""Post hoc timing-only control: the very same extra features available for a fixed
number of updates per request. No decoder coefficients, labels, or extra optimization
are used to decide activation. This is an offline diagnostic, not a deployed task classifier."""
from trial import *
import csv
from summary import sign,save
def make(f,s,stamp):
    out=paths(f,s)
    dst=out/'temporary.json'
    if dst.exists():
        assert common.read(dst)['stamp']==stamp
        return
    parent=common.read(folder(f,s)/'manifest.json')
    old=common.read(out/'scores.json')
    ag=parent['schedule']
    d=stream(f,s);bags={i:d.probe(i) for i in (1,2,3)}
    g=torch.Generator().manual_seed(common.seed_for('fixed-readout-v1',f,s))
    # Same frozen label-independent projection as the terminal sensitivity.
    u=torch.linalg.qr(torch.randn((128,8),generator=g,dtype=torch.double),mode='reduced').Q
    result=[]
    for j,tau in enumerate(parent['edges'],1):
        for lag in (100,200):
            t=tau-1+lag
            model=get_model(f,s,t)
            off=next(v for v in old['all_results'] if v['arm']=='base' and v['t']==t)
            on={}
            for name,stage,col,n in d.defs:
                if j!=stage:continue
                b=bags[3 if name=='S3_branch' else j]
                feats={}
                for role in st.ROLES:
                    h,z,_=features(model,b[role]['x'])
                    feats[role]=torch.cat((z,h@u),1)
                on[name]=head(feats,b,col,n)['BA']
            assert set(on)==set(off['tasks'])
            result.append(dict(seed=s,src=f,t=t,stage=j+1,lag=lag,off=off['mean_BA'],on=fmean(on.values()),tasks=on,base=off['tasks']))
    common.save(dst,dict(stamp=stamp,base=sha(out/'scores.json'),times=ag,measurements=result))
def active_at(t,duration,schedule):
    return int(any(v<=t<v+duration for v in schedule))
def tally():
    raw=[];avg=[];details={}
    for f,s in itertools.product(gens,seeds):
        q=paths(f,s);r=common.read(q/'temporary.json')
        assert r['base']==sha(q/'scores.json') and r['stamp']==sha(HERE/'temporary_lock.json')
        for delay,a,span in itertools.product(delays,arms,range(10,201,10)):
            req=r['times'][str(delay)][a]
            assert len(req)==2 and req[1]-req[0]>=320 and req[-1]+span<=3001
            for mt in r['measurements']:
                use=active_at(mt['t'],span,req)
                raw.append({k:v for k,v in mt.items() if k not in ('tasks','base')}|dict(delay=delay,arm=a,span=span,extra_dim_steps=len(req)*8*span,active=use,score=mt['on'] if use else mt['off']))
    for delay,span in itertools.product(delays,range(10,201,10)):
        vals={};rec={'delay':delay,'span':span,'active_steps':span*2,'extra_dim_steps':8*span*2}
        for a in arms:
            group=[r for r in raw if (r['delay'],r['span'],r['arm'])==(delay,span,a)]
            assert len(group)==96
            vals[a]=[fmean(r['score'] for r in group if r['seed']==s)for s in seeds]
            rec[a]=fmean(vals[a]);rec[a+'_coverage']=sum(r['active']for r in group)
            for lag in (100,200):
                rec[a+'_'+str(lag)]=fmean(r['score'] for r in group if r['lag']==lag)
            rec['base']=fmean(r['off'] for r in group);rec['always']=fmean(r['on'] for r in group)
        avg.append(rec)
        details[str(delay)+'_'+str(span)]={a:sign(vals['ema_R'],vals[a]) for a in arms[1:]}|dict(both=sum(u>max(v,w)+1e-9 for u,v,w in zip(*(vals[a] for a in arms))))
    save('temporary_summary',avg)
    save('temporary_anchors',[r for r in raw if r['span'] in (100,200)])
    common.save(HERE/'temporary_signs.json',details)
    for k in avg:
        if k['span'] in (100,200):print(k)
if __name__=='__main__':
    lock=HERE/'temporary_lock.json'
    decl=dict(primary=prepare(),code=sha(__file__),basis=sha(HERE/'equal_width.py'),context='Exploratory timing-only check after looking at the adaptive and equal-width totals. Evaluate all 10..200 durations on a ten-step grid, no optimization or inferential claim. Report 100/200 (one and two original 100-step delays). Only task BA on the arriving stage at 100 and 200 updates. No assertion on times not measured or persistent generative edits.')
    if not lock.exists():common.save(lock,decl)
    assert common.read(lock)==decl
    for s,f in itertools.product(seeds,gens):
        make(f,s,sha(lock))
        print('temporary support',f,s,flush=True)
    tally()
