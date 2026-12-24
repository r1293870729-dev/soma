"""Schedules read the arrived scalar logs and frozen calibration only. No event boundaries or BA."""
from pathlib import Path
import csv, json, hashlib, random, math
from statistics import median, fmean
HERE=Path(__file__).resolve().parent
def get(p):return json.loads((HERE/p).read_text(encoding='utf-8'))
def records(p):
    with (HERE/p).open(encoding='utf-8-sig',newline='')as h:return list(csv.DictReader(h))
A=get('plans/analysis.json')
P=get('plans/parents.json')
def qtile(x,p):
    return sorted(x)[math.ceil(len(x)*p)-1]
def make_trace(steps,cut):
    gradient=[float(z['g'])for z in steps]
    assert [int(z['t']) for z in steps]==list(range(1,len(steps)+1))
    out=[]
    smooth={t:(gradient[t-1]+gradient[t-11])/2 for t in range(20,len(steps)+1,10)}
    for t in range(520,min(A['last'],len(steps))+1,10):
        # Two nonoverlapping most recent 10-update blocks with their disjoint past.
        means=[fmean(float(z['R'])for z in steps[u:u+10])for u in range(t-220,t,10)]
        old=means[:-2];m=median(old);mad=max(1e-6,1.4826*median(abs(q-m)for q in old))
        up=(min(means[-2:])-m)/mad; down=(m-max(means[-2:]))/mad
        local=qtile([smooth[u]for u in range(t-110,t-10,10)],A['quantile'])
        h=max(local,cut['g']);v=smooth[t]
        g=v<h;fixed=v<cut['g']
        R=(float(steps[t-1]['R'])+float(steps[t-11]['R']))/2
        prev=out[-1] if out else {}
        out.append(dict(t=t,g=v,fixed=cut['g'],limit=h,local=local,low=g,low_old=fixed,
             eligible=g and prev.get('low',False),eligible_old=fixed and prev.get('low_old',False),
             R=R,level=R>cut['R'],up=up,down=down,shock=max(up,down)))
    return out
def block(t):return next((i for i,(l,h) in enumerate(A['slots'])if l<=t<=h),None)
def new_requests(trace,adaptive=True,two_sides=True,delay=None,patience=None,threshold=None):
    delay=A['wait'] if delay is None else delay
    patience=A['patience'] if patience is None else patience
    limit=A['h'] if threshold is None else threshold
    next_alert=0;pending=None;armed=True;signals=[];requests=[];busy=set()
    for p in trace:
        t=p['t'];s=p['shock'] if two_sides else p['up']
        if s<=limit:armed=True
        first=max(520,A['first']-delay)
        if pending is None and first<=t<=A['last']-delay and s>limit and armed and t>=next_alert:
            pending=dict(start=t,due=t+delay,expiry=min(t+delay+patience,A['last']),score=s,
                 direction='up' if (not two_sides or p['up']>=p['down']) else 'down',status='pending',request=None)
            signals.append(pending);next_alert=t+A['rearm'];armed=False
        if pending is None or t<pending['due']:continue
        j=block(t)
        if j is None:continue
        if j in busy:
            pending.update(status='slot_used');pending=None;continue
        if p['eligible'if adaptive else 'eligible_old']:
            busy.add(j);requests.append(t);pending.update(status='request',request=t);pending=None
        elif t==pending['expiry']:
            pending.update(status='expired');pending=None
    return requests,signals
def raw_clock(x,adaptive=False,off=False):
    count=0;req=[]
    for z in x:
        ok=off or z['low'if adaptive else 'low_old']
        count=count+1 if ok and z['level']else 0
        if count>=2:
            if block(z['t'])is not None:req.append(z['t'])
            count=0
    return req
def matches(eligible,n,f,seed):
    """Use ONLY N and common eligibility. Never receive the alert trace, selected times, events or scores."""
    assert 0<=n<=2
    if n==0:return [],[]
    bands=A['slots'] if n==2 else [(A['first'],A['last'])]
    seed_int=int.from_bytes(hashlib.sha256(f'v5-independent-clock/{f}/{seed}'.encode()).digest()[:8],'little')
    rng=random.Random(seed_int);period=[];rand=[]
    for lo,hi in bands:
        grid=[t for t in eligible if lo<=t<=hi];assert grid
        period.append(min(grid,key=lambda t:(abs(t-(lo+hi)/2),t)))
        rand.append(rng.choice(grid))
    return period,rand
def plan(steps,cut,f,seed):
    x=make_trace(steps,cut)
    e=[p['t']for p in x if block(p['t'])is not None and p['eligible']]
    req,alerts=new_requests(x)
    periodic,randomised=matches(e,len(req),f,seed)
    schemes=dict(ema=req,periodic=periodic,random=randomised)
    for k,times in schemes.items():
        assert len(times)==len(req)==len(set(times)) and set(times)<=set(e)
    shadows=dict(level_fixed=raw_clock(x),level_local=raw_clock(x,True),level_no_gradient=raw_clock(x,off=True),
        up_fixed_due=new_requests(x,False,False,patience=0)[0],up_fixed_wait=new_requests(x,False,False)[0],
        up_local_wait=new_requests(x,True,False)[0],both_fixed_wait=new_requests(x,False,True)[0])
    return dict(trace=x,eligible=e,alerts=alerts,requests=schemes,shadows=shadows)
def event_map(edges,clk):
    return [dict(tau=e,stage=j+2,pick={a:next((t for t in v if e<=t<e+500),None)for a,v in clk['requests'].items()})for j,e in enumerate(edges)]
def first_pass(t,events):return next((z for z in events if t in z['pick'].values()),None)
def prefix_test(steps,cut,f,s,clk):
    for t in sorted(set(clk['requests']['ema']+[720,1350,1690,2210,min(2600,len(steps))])):
        if t>len(steps):continue
        part=make_trace(steps[:t],cut)
        assert part==[r for r in clk['trace'] if r['t']<=t]
        assert new_requests(part)[0]==[v for v in clk['requests']['ema']if v<=t]
    assert all(100<=v['request']-v['start']<=200 for v in clk['alerts']if v['request']is not None)
if __name__=='__main__':
    assert matches([],0,'test',0)==([],[])
    base=[dict(t=t,up=8 if t==620 else 0,down=0,shock=8 if t==620 else 0,eligible=t==760,eligible_old=False)for t in range(520,1600,10)]
    assert new_requests(base)[0]==[760] and new_requests(base,False)[0]==[]
    assert new_requests(base,False)[1][0]['status']=='expired'
    assert new_requests([dict(t,up=0,down=t['up'])for t in base])[0]==[760]
    assert not new_requests([dict(t,up=0,down=t['up'])for t in base],two_sides=False)[0]
    for f in P['families']:
        cut=get('prior/thresholds_'+f+'.json')['cut']
        for s in (82601,82602,82611,82612,82613):
            p=Path('prior')/f'{f}_{s}';z=records(p/'steps.csv')
            c=plan(z,cut,f,s);prefix_test(z,cut,f,s,c)
            for v,r in zip(c['trace'],get(p/'ready.json')['grid'][1:]):assert abs(v['up']-r['rise'])<1.e-8
            if s>82602:
                x=get(p/'schedule.json')['gate']
                assert c['shadows']['level_fixed']==[t for t in x['requests']['ema']if block(t)is not None]
                assert c['eligible']==sorted(set(c['eligible'])|{t for t in x['eligible']if block(t)is not None})
    print('Passed independent chronology, sign, N=0, expiry, no-loss eligible superset and archived clock tests')
