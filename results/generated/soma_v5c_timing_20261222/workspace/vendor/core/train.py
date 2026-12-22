"""Only learn on the stream, never receive labels or read decisions. Snapshot all scheduled opportunities."""
from protocol import *
@torch.no_grad()
def reference(d,tr):
    bank={};ids={}
    for key,role in [('white','white'),('edge','edge'),('edge-cover','edge_cover')]:
        xs=d.block(0,role)
        z=torch.cat([tr.resid(x.to(DEVICE)).cpu() for x in xs.split(128)],0)
        bank[key]=d.proj(z).double().numpy()
        ids[key]=[str(i)for i in d.ids(0,role)]
    fixed=FixedPsi.fit(bank['white'],bank['edge'],SignalConfig(**C['signal']),ids)
    save(d.dest/'reference.json',dict(reference=fixed.reference_hash(),mean=fixed.mean,inverse=fixed.inverse_sqrt,
        edge=fixed.edge,metadata=fixed.metadata,cover=fixed.coverage(bank['edge-cover'])))
    return fixed
def path(d,t):return d.dest/'snap'/f'{t:04}.pt'
def run(d):
    if (d.dest/'done.json').exists():return
    t0=time.monotonic();u=d.seed;end=1700 if d.stable else 3000
    print('begin',u,DEVICE,end,flush=True)
    m=initialize('cifar',u);init=digest(m.pack())
    tr=Train(m,Adam(m));fixed=None;ema=Observer(d.proj);rows=[]
    spec=read(HERE/'checks/gates.json') if u!=STABLE[0] else {}
    keep=set(range(500,end+1,100)) if d.stable else {500,1000,1010,1500,2000,2010,2500,3000}
    if u==STABLE[0]:keep.update(range(550,1701,50))
    if not d.stable:keep.update(range(100,3001,100))
    for t in range(1,end+1):
        img,h=d.online(t);x=img.to(DEVICE)
        res=tr.resid(x[:64]).cpu()
        v=ema.update(res)
        q=fixed.measure_window(d.proj(res).double().numpy()) if fixed else None
        total,g,mse,kl,aux=values(tr.update(x,d.name,t))
        rows.append(dict(t=t,order=h,loss=total,g=g,mse=mse,kl=kl,aux=aux,ema_R=v['ema_R'],native=v['ema_Xi'],
                       manual_Psi=q['psi'] if q else None,magnitude=q['mean_total_variance'] if q else None))
        if t==500:fixed=reference(d,tr)
        if spec and t%10==0 and t>=550:
            cal=schedule(rows,spec,d.seed)
            if any(t in v for v in cal['first'].values()) or (d.stable and any(t in v for v in cal['requests'].values())):
                keep.add(t)
        if t in keep:
            model,opt=tr.snapshot();z=pack_pair(model,opt)
            assert opt.updates==t
            rows[-1]['snapshot']=digest(z)
            checkpoint(path(d,t),z)
        if t%100==0:
            print(u,t,'mse',round(mse,5),'elapsed',round(time.monotonic()-t0,2),flush=True)
            save(d.dest/'progress.json',dict(step=t,total=end,elapsed=time.monotonic()-t0))
    if u==STABLE[0]:
        spec=gates(rows);save(HERE/'checks/gates.json',spec)
    cal=schedule(rows,spec,d.seed)
    save(d.dest/'trace.json',rows);save(d.dest/'schedule.json',cal)
    save(d.dest/'done.json',dict(seed=u,steps=end,device=DEVICE,time=time.monotonic()-t0,init=init,hash=sha(d.dest/'trace.json'),projection=d.proj.sha256,checkpoints=sorted(keep)))
    print('done',u,{k:len(v)for k,v in cal['requests'].items()},cal['first'],flush=True)
if __name__=='__main__':
    freeze();a=assets();parts=partition(a)
    for s in STABLE+SEEDS:
        run(Data(a,parts,s))

