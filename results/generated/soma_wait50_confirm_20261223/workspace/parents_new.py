"""Train unchanged SOMA parents, pointwise EMA and paired counterfactuals. No downstream labels."""
from pathlib import Path
from streams_new import *
from tempfile import TemporaryDirectory
import shutil
def forkstate(tr,o):
    return copy.deepcopy((c.freeze(tr),o.pack()))
def restore(d,pair):
    a,b=copy.deepcopy(pair);tr=c.thaw(a,d.dev);ob=c.st.make_obs(d);ob.load(b)
    assert c.digest(ob.pack())==c.digest(b) and tr.steps==a['step']
    return tr,ob
def dump_snapshot(p,tr):
    a=c.freeze(tr)
    for sl in a['optimizer']['slots'].values():sl['age']=sl['age'].to(torch.int32)
    c.checkpoint(p,a)
def parent(f,s):
    lock=locked();d=Stream(f,s)
    assert d.dev==('cpu' if d.ds=='controlled' else 'mps')
    home=d.folder;home.mkdir(exist_ok=True,parents=True)
    ready=home/'ready.json'
    if ready.is_file():
        assert c.read(ready)['lock']==lock
        return
    if shutil.disk_usage(ROOT).free<25*2**30:raise RuntimeError('low disk')
    start=time.time();print('begin',d.name,d.edges,d.dev,flush=True)
    tr,ob=c.build(d);prefix=[];watch={e+h-1 for e in d.edges for h in P['horizons']}
    total=6000-(d.edges[0]-1)+500*len(P["negative"]);done=0
    def mark(kind,t):
        set_status(home/'parent_progress.json',case=kind,t=t,done=done,total=total,seconds=time.time()-start)
    def take(t,path,rows):
        nonlocal done
        rows.append(step(d,tr,ob,t));done+=1
        if done%100==0:mark(d.case,t)
        if done%500==0:print('progress',d.name,d.case,t,done,total,round(time.time()-start,1),flush=True)
        if t%10==0 and G.block(t)!=None:
            # Only gradient-eligible states are needed. Never use a future row for this check.
            q=G.make_trace(rows,d.cfg['cut'])[-1];assert q['t']==t
            if q['eligible']:dump_snapshot(path/(str(t)+'.pt'),tr)
    units={}
    with TemporaryDirectory(dir=home,prefix='prefix_')as folder:
        shared=Path(folder)
        for t in range(1,d.edges[0]):take(t,shared,prefix)
        fork1=forkstate(tr,ob);initial=c.digest(fork1)
        for kind in P['main']:
            d.case=kind;path=home/kind;path.mkdir(exist_ok=True)
            tr,ob=restore(d,fork1);rows=list(prefix)
            with TemporaryDirectory(dir=home,prefix='grid_')as tmp:
                for t in range(d.edges[0],3001):
                    if kind=='abrupt' and 'one' in P['negative'] and t==d.edges[1]:fork2=forkstate(tr,ob);two=list(rows)
                    take(t,Path(tmp),rows)
                    if t in watch:c.checkpoint(path/'points'/f'{t}.pt',tr.m.pack())
                clk=schedule(rows,f,s);times=sorted({k for y in clk['requests'].values()for k in y})
                keep={}
                for t in times:
                    original=(shared if t<d.edges[0] else Path(tmp))/f'{t}.pt'
                    dest=path/'scratch'/original.name;dest.parent.mkdir(exist_ok=True)
                    shutil.copyfile(original,dest);keep[t]=dict(file_hash=c.sha(dest),stream=rows[t-1]['order'])
                assert len(rows)==tr.steps==3000
                c.save(path/'steps.json',rows)
                meta=dict(source=f,seed=s,case=kind,lock=lock,device=d.dev,edges=d.edges,prefix=initial,
                       clock=clk,snapshots=keep,steps_sha=c.sha(path/'steps.json'),points={t:c.sha(path/'points'/f'{t}.pt')for t in sorted(watch)})
                c.save(path/'parent.json',meta);units[kind]=c.sha(path/'parent.json')
                print('locked',d.name,kind,len(times),clk['requests'],flush=True)
    for kind in P['negative']:
        d.case=kind
        snap,pre=(fork2,two) if kind=='one' else (fork1,prefix)
        tr,ob=restore(d,snap);tau=len(pre)+1;rows=list(pre)
        for t in range(tau,tau+500):
            rows.append(step(d,tr,ob,t));done+=1
            if done%100==0:mark(kind,t)
        clk=online(rows,f,s)
        c.save(home/(kind+'.json'),dict(case=kind,tau=tau,prefix=c.digest(snap),clock=clk,series=rows[-500:],lock=lock))
        units[kind]=c.sha(home/(kind+'.json'))
    assert done==total and c.digest(fork1)==initial
    mark('done',3000)
    c.save(ready,dict(lock=lock,source=f,seed=s,device=d.dev,edges=d.edges,units=units,trained_updates=done,seconds=time.time()-start))
    print('completed',d.name,total,round(time.time()-start,1),flush=True)
def check():
    for f in P['sources']:
        d=Stream(f,P['check_seed'])
        signals=[]
        for case in P['main']+P['negative']:
            d.case=case
            for k in d.edges:
                x,h=d.online(k+98)
                assert x.shape[0]==128 and torch.isfinite(x).all()
                keys=[a for r in ('warm','eval','future') for a in d.role(r,k+98,256)[1]]
                assert len(set(keys))==768
        assert len(set(d.edges))==2
        print('inputs OK',f,tuple(x.shape),d.dev,flush=True)
    print('done',flush=True)
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='lock':
        assert not (ROOT/'parent_lock.json').exists()
        c.save(ROOT/'parent_lock.json',dict(files=parent_files(),time=time.strftime('%Y-%m-%d %H:%M:%S %z')))
    elif cmd=='check':check()
    else:
        for f,s in jobs(cmd):
            if len(sys.argv)<3 or int(sys.argv[2])==s:parent(f,s)
