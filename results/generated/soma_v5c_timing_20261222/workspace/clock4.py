"""No probe labels, scores, or true transition clocks in the deployable schedules."""
from common4 import *
from operators4 import RULE
def qtile(v,q):
    if not v:raise ValueError('empty calibration')
    return sorted(v)[max(0,math.ceil(len(v)*q)-1)]
def smooth(trace):
    g=[row for row in trace if row['t']<=P['decision_end']]
    signals=['g','R','M','psi']
    return [dict(t=b['t'],rise=b['rise'],**{k:(a[k]+b[k])/2 for k in signals}) for a,b in zip(g,g[1:])]
def threshold(fit):
    b=smooth(fit);g=qtile([v['g']for v in b],P['grad_q'])
    joint=[(a,z)for a,z in zip(b,b[1:])if max(a['g'],z['g'])<g]
    return dict(g=g,**{k:qtile([min(a[k],z[k])for a,z in joint],RULE['threshold_q'])for k in ('R','M','psi')})
def paired(t,n,seed):
    assert n<=len(t)
    if n==0:return [],[]
    return [t[(2*i+1)*len(t)//(2*n)]for i in range(n)],sorted(random.Random(seed).sample(t,n))
def policy(trace,cut,source,seed):
    b=smooth(trace)
    req={k:[]for k in RULE['arms']}
    eligible=[];events=[];priorlow=False;counts=dict(psi=0,ema=0,variance=0)
    for v in b:
        t=v['t'];low=v['g']<cut['g']
        if low and priorlow:eligible.append(t)
        priorlow=low
        flags=dict(psi=v['psi']>cut['psi'],ema=v['R']>cut['R'],variance=v['M']>=cut['M'])
        for i,r in flags.items():
            counts[i]=counts[i]+1 if low and r else 0
            if counts[i]>=2:
                assert t in eligible
                req[i].append(t);counts[i]=0
        events.append(dict(**v,low=low,eligible=bool(eligible and eligible[-1]==t),**{k+'_high':a for k,a in flags.items()}))
    grid=[e['t']for e in trace if e['t']<=P['decision_end']]
    # Historical +100, with original 320-step re-arm. No deadline substitution.
    armed=True;nextt=510;due=None
    for v in trace:
        t=v['t']
        if t>P['decision_end']:break
        if t==due:
            req['open100'].append(t);due=None
            if t in eligible:req['wait'].append(t)
        elif due is None and t<=P['decision_end']-100:
            if v['rise']<=H:armed=True
            elif armed and t>=nextt:armed=False;due=t+100;nextt=t+320
    l=RULE['interval'];req['periodic']=eligible[l-1::l]
    req['random']=sorted(random.Random(seed_for('ten-percent',source,seed)).sample(eligible,len(eligible)//l))
    req['Nperiod'],req['Nrandom']=paired(eligible,len(req['ema']),seed_for('matched-natural-only',source,seed))
    req['openPeriod'],req['openRandom']=paired(grid,len(req['open100']),seed_for('matched-delayed-only',source,seed))
    for a,r in req.items():
        assert len(r)==len(set(r))and set(r)<=(set(grid)if a.startswith('open')else set(eligible))
    return dict(eligible=eligible,trace=events,requests=req)
def external(gate,edges):
    sched=copy.deepcopy(gate['requests']);matches=[]
    for j,tau in enumerate(edges):
        inwin=lambda t:tau<=t<tau+500
        avail=[t for t in gate['eligible']if inwin(t)]
        if avail:sched['oracle'].append(avail[0])
        use={a:next((t for t in ts if inwin(t)),None) for a,ts in sched.items()}
        matches.append(dict(stage=j+2,tau=tau,eligible=len(avail),pick=use))
    return matches
def gradinfo(r,cut):
    grid={i['t']:i for i in smooth(r['grid'])}
    z=[]
    for v in r['gradtest']:
        if v['crossing']or v['t']not in grid:continue
        z.append(dict(**v,low=grid[v['t']]['g']<cut['g'],early=any(tau<=v['t']<tau+200 for tau in r['edges'])))
    return z

