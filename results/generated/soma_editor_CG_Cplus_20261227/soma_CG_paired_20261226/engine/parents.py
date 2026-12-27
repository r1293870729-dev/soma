"""No-edit trajectories only. Freeze the clocks and the parent trace before selecting any treatment."""
from common4 import *
import traceback,shutil,tempfile
import gates as G
def lock():
    return {p:sha(ROOT/p)for p in ['parents.py','common4.py','plans/parents.json','vendor/configs/frozen.json']}
def marks(d):
    return {v-1+i for v in d.edges for i in MARKS} if d.kind=='test' else set()
@torch.no_grad()
def predcheck(tr,d,x,t):
    eps=noise(tr.m,d.name,'continue-only',t,len(x)).to(d.dev)
    j=[float(objective(tr.m,b.to(d.dev),z)[0]) for b,z in zip(x.split(64),eps.split(64))]
    return j
def parent(f,s):
    start=epoch_clock();d=Source(f,s);out=d.folder;done=out/'ready.json'
    if done.exists():
        assert read(done)['lock']==lock();return
    if shutil.disk_usage(ROOT).free<35*2**30:raise RuntimeError('low disk')
    tr,obs=build(d);initial=state(tr);total=P['eval_steps']if d.kind=='test'else P['stable_steps']
    buf=tempfile.TemporaryDirectory(prefix='new_grid_',dir=out)
    grid=[];allrows=[];hist={};pre={};gradtest=[];watch=marks(d)
    for t in range(1,total+1):
        xx,order=d.online(t)
        v=tr.update(xx.to(d.dev),d.name,t).cpu().tolist()
        assert all(math.isfinite(x)for x in v)
        residual=tr.residual.cpu()
        r=obs.update(residual);psi=var=None
        if t==500:
            ref,meta=reference(d,tr,obs);checkpoint(out/'reference.pt',tr.m.pack())
        if t>=510 and t%10==0:
            q=ref.measure_window(-obs.proj(residual)[-64:].double().numpy());psi=q['psi'];var=q['mean_total_variance']
        allrows.append(dict(t=t,g=v[1],J=v[0],mse=v[2],R=r['ema_R'],psi=psi,M=var,order=order))
        if t>=510 and t%10==0:
            row=allrows[-1]
            grid.append(dict(t=t,**{i:row[i]for i in ('R','psi','M','g')},rise=detect(allrows)['score']))
            if d.kind=='test':
                keep=G.A['first']<=t<=G.A['last']
            else:keep=t>=600 and t%100==0
            if keep:
                ck=Path(buf.name)/f'{t}.pt'
                val=freeze(tr);ck.parent.mkdir(exist_ok=True)
                # Adam ages are integer counts and fit int32 for this 3000-step study.
                for sl in val['optimizer']['slots'].values():sl['age']=sl['age'].to(torch.int32)
                checkpoint(ck,val)
                hist[t]=dict(file_hash=sha(ck),obs=digest(obs.pack()),stream=order)
        if t in pre:
            x,a=pre.pop(t);b=predcheck(tr,d,x,t-20)
            diff=np.subtract(a,b);se=float(np.std(diff,ddof=1)/2)
            gradtest.append(dict(t=t-20,gain=float(diff.mean()),se=se,clear=bool(diff.mean()>2*se),crossing=d.phase(t)!=d.phase(t-20)))
        if 550<=t<=total-20 and t%50==0:
            x,_=d.role('future',t,256)
            pre[t+20]=(x,predcheck(tr,d,x,t))
        if t in watch or t==total:
            checkpoint(out/'points'/f'{t}.pt',tr.m.pack())
        if t%200==0 or t==total:
            mark(d,'progress',t=t,total=total,seconds=epoch_clock()-start)
            if t%500==0:print(d.name,t,round(epoch_clock()-start,1),flush=True)
    assert not pre and len(hist)==(200 if d.kind=='test'else 8)
    # Same snapshots at selected instants, store only what the locked clocks requested.
    if d.kind=='test':
        clock=G.plan(allrows,G.get('prior/thresholds_'+f+'.json')['cut'],f,s)
        G.prefix_test(allrows,G.get('prior/thresholds_'+f+'.json')['cut'],f,s,clock)
        used={t for v in clock['requests'].values() for t in v}
    else: used=set(hist)
    (out/'scratch').mkdir(exist_ok=True)
    hist={k:hist[k] for k in sorted(used)}
    for k in hist:
        path=out/'scratch'/f'{k}.pt'
        (Path(buf.name)/f'{k}.pt').replace(path)
        assert sha(path)==hist[k]['file_hash']
    buf.cleanup()
    table(out/'steps.csv',allrows)
    meta['cover'].pop('rows')
    save(done,dict(lock=lock(),kind=d.kind,f=f,s=s,device=d.dev,init=initial,terminal=state(tr),edges=d.edges,
        snapshots=hist,ref=meta,grid=grid,gradtest=gradtest,stream=digest([x['order']for x in allrows]),seconds=epoch_clock()-start))
def jobs(which):
    for key,h in read(ROOT/'vendor/configs/frozen.json')['files'].items():assert sha(ROOT/'vendor'/key)==h,key
    for s in [P['cover']]+P['eval']:
        for f in P['families']:
            if which not in (f,'all','cpu' if family(f)=='controlled'else 'gpu'):continue
            try:parent(f,s)
            except Exception:
                print('ERROR',f,s,traceback.format_exc(),flush=True)
                save(ROOT/'logs'/(label(f,s)+'.error.json'),dict(error=traceback.format_exc()))
                raise
if __name__=='__main__': jobs(sys.argv[1])
