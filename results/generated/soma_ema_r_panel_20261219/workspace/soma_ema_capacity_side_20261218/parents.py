"""Independent CPU-only parent streams. The monitor sees no probe, shift time or treatment."""
import os,sys,math,time,json,hashlib,copy
from pathlib import Path
HERE=Path(__file__).resolve().parent
P=HERE.parent/'soma_ema_p3_20261218'
B=HERE.parent/'soma_ema_common_20261216'
os.environ.update(SOMA_DEVICE='cpu',KMP_USE_SHM='0',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
sys.path.insert(0,str(P))
import engine as eg
import streams as st, design, data, common
from common import digest,torch,sha,np
from model import SOMA
from design import Train
from audit_selected import sched
assert design.DEVICE=='cpu' and torch.get_num_threads()==1
seeds=list(range(67101,67113))
gens=['product_fourier','mixed_harmonics']
arms=['ema_R','periodic','random']
delays=[0,100]
def folder(f,s):
    return HERE/'streams'/(f+'_'+str(s))
def edges(s):
    return [l+int(hashlib.sha256(f'side-seed-v1-{s}-{j}'.encode()).hexdigest(),16)%301 for j,l in enumerate([851,1851])]
def stream(f,s):
    st.OUT=HERE/'runtime'/'unit'
    st.STA=HERE/'runtime'/'cache'
    data.ROOT=HERE/'runtime'
    if s in seeds:st.P['layouts'][str(s)]=edges(s)
    return st.Stream(f,s,4)
def get_model(f,s,t):
    p=folder(f,s);info=json.loads((p/'manifest.json').read_text())
    file=p/f'{t}.pt'
    assert sha(file)==info['snapshots'][str(t)]
    return SOMA.unpack(torch.load(file,map_location='cpu',weights_only=True)).eval()
def create(f,s):
    p=folder(f,s);p.mkdir(exist_ok=True,parents=True)
    manifest=p/'manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())['code']==sha(__file__)
        return
    tic=time.monotonic()
    d=stream(f,s);m,o=st.init(d);init=digest(m.pack())
    tr=Train(m,o);obs=st.make_obs(d)
    rows=[];states={}
    # At most seven requests can be placed on the common calendar.
    targets={t for n in range(1,8) for a in arms[1:] for t in sched(n,a,s,f)}
    alarms={delay:eg.Online('up',delay) for delay in delays}
    req={k:[] for k in delays}
    # These additional captures are for evaluation only, never for triggering.
    eval_t={tau-1+k for tau in d.edges for k in (0,100,200,500)} | {3000}
    for t in range(1,3001):
        rows.append(st.step(d,tr,obs,t))
        if t%10==0:
            for delay,det in alarms.items():
                tt=det.tick(rows)
                if tt:
                    req[delay].append(t);targets.add(t)
        if t in eval_t or t in targets:
            states[t]=copy.deepcopy(tr.m.pack())
    assert tr.steps==3000 and len(tr.m.cids)==4
    agendas={}
    for delay in delays:
        tt=req[delay];assert tt==[e[0] for e in eg.decisions(rows,'up',delay)]
        agendas[delay]={'ema_R':tt,**{a:sched(len(tt),a,s,f) for a in arms[1:]}}
        for arm,times in agendas[delay].items():
            assert len(times)==len(tt) and all(v-u>=320 for u,v in zip(times,times[1:]))
            eval_t.update(times)
    for t in sorted(eval_t): common.checkpoint(p/f'{t}.pt',states[t])
    common.save(p/'trace.json',rows)
    common.save(manifest,dict(source=f,seed=s,init=init,steps=tr.steps,code=sha(__file__),
        schedule=agendas,trace=sha(p/'trace.json'),end=digest(m.pack()),cal=eg.H,
        edges=d.edges,order=digest([x['order'] for x in rows]),snapshots={str(t):sha(p/f'{t}.pt') for t in sorted(eval_t)}))
    print(time.strftime('%H:%M:%S'),f,s,'OK',round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':
    eg.check_headers()
    assert not set(seeds)&set(eg.PLAN['dev']+eg.PLAN['holdout']+st.P['confirm'])
    for seed in seeds:
        for f in gens:create(f,seed)
