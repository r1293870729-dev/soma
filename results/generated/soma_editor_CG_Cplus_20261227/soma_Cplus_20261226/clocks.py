import sys,random,hashlib,math
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'engine'))
import gates as G
def rv(*args):return random.Random(int.from_bytes(hashlib.sha256('/'.join(map(str,args)).encode()).digest()[:8],'big'))
import json
_CONFIG=json.loads((ROOT/'plan.json').read_text())
def edges(seed):
    timing=915300 if seed==_CONFIG['check_seed'] else _CONFIG['timing_seed'][str(seed)]
    r=rv('timing-v1',timing)
    while True:
        a,b=r.randint(701,1360),r.randint(1701,2360)
        if b-a>=650:return [a,b]
def detect(trace):
    alerts=[];armed=True;next_at=0
    for u in trace:
        t=u['t']
        if u['shock']<=G.A['h']:armed=True
        elif armed and t>=next_at and 610<=t<=2500:
            alerts.append(dict(start=t,direction='up' if u['up']>=u['down'] else 'down',score=u['shock']))
            armed=False;next_at=t+320
    return alerts
def apply(eligible,targets,wait):
    used=set();times=[];events=[]
    for x in targets:
        start=x+wait
        q=next((t for t in eligible if start<=t<=start+100 and G.block(t) not in used),None)
        if q is not None:used.add(G.block(q));times.append(q)
        events.append(dict(start=x,request=q))
    return times,events
def online(rows,f,s):
    cut=G.get('prior/thresholds_'+f+'.json')['cut']
    trace=G.make_trace(rows,cut);alerts=detect(trace)
    e=[v['t']for v in trace if v['eligible'] and G.block(v['t'])is not None]
    clocks={};events={}
    for delay in (50,100):
        k='ema'+str(delay)
        clocks[k],events[k]=apply(e,[a['start']for a in alerts],delay)
    r=rv('live-independent',f,s)
    for k,cal in [('period_live',[1100,2100]),('random_live',[r.randrange(610,1510,10),r.randrange(1610,2510,10)])]:
        clocks[k],events[k]=apply(e,cal,0)
    return dict(requests=clocks,events=events,alerts=alerts,eligible=e)
def schedule(rows,f,s):
    q=online(rows,f,s);times=q['requests']
    for a in ('50','100'):
        n=len(times['ema'+a])
        p,r=G.matches(q['eligible'],n,f,s)
        times['period'+a]=p;times['random'+a]=r
        assert len(p)==len(r)==n
    for z in times.values():assert len(z)==len(set(z))<=2 and set(z)<=set(q['eligible'])
    for k in sorted(set(t for h in q['events'] for t in times[h])|{710,1400,2250,2600}):
        short=online(rows[:k],f,s)
        for h,a in short['requests'].items():assert a==[t for t in times[h] if t<=k]
    return q
