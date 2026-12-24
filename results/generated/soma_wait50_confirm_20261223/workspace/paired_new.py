"""No label access. Locked isolated treatment on all unique no-edit snapshots."""
from streams_new import *
import editor5 as ed
import checked8 as check
import veto6,shutil
from pathlib import Path
veto6.paired_ridge=check.checked
def signature():
    return digest_files([ROOT/k for k in ('paired_new.py','parent_lock.json','score_new.py')])
def check_lock():
    assert c.read(ROOT/'treatment_lock.json')['files']==signature()
    return c.sha(ROOT/'treatment_lock.json')
def evaluate(d,t,arms,costs,oldids):
    # Each evaluation uses only a held-out sample of the currently available distribution.
    e,i=d.role('eval',t,256);x,j=d.role('future',t,256)
    assert len(set(i+j+oldids))==768
    base=arms['null'].m
    b=ed.examine(base,e.to(d.dev),d,t)[0];bx=veto6.embed(base,x,d.dev)
    result={}
    for k,cost in costs.items():
        a=arms[k].m
        y=ed.examine(a,e.to(d.dev),d,t)[0]
        comp=ed.comp(b,y,cost)
        rep=veto6.paired_ridge(veto6.embed(a,x,d.dev),bx,x.double().flatten(1).numpy())
        result[k]=dict(step=t,cost=cost,null=b,pred=y,j=comp,linear=rep,J=comp['pass_gain'],
             rep_safe=bool(rep['delta']>rep['se'] and comp['gain']-cost>=-comp['se']),eval=c.digest(i),current=c.digest(j))
    return result
def perform(d,path,meta,t,rows,stamp):
    out=path/'trial'/str(t);out.mkdir(parents=True,exist_ok=True)
    done=out/'record.json';snap=path/'scratch'/f'{t}.pt'
    assert c.sha(snap)==meta['snapshots'][str(t)]['file_hash']
    if done.is_file():
        r=c.read(done);assert r['lock']==stamp and r['parent_sha']==c.sha(snap)
        return r
    begin=time.time()
    assignments=[name for name,q in meta['clock']['requests'].items() if t in q]
    assert assignments
    multi=False  # Timing-only replication. Grow and equal-warm null at every request.
    m,o=c.thaw(c.fileload(snap),'cpu').snapshot()
    ed.registry(m,o)
    assert o.updates==t and len(m.cids)==4 and len(m.nids)==2
    initial=c.digest([m.pack(),o.pack()]);w,ids=d.role('warm',t,256)
    props,skipped=ed.evidence(m,w,c.st.make_obs(d).proj)
    candidates={}
    for q in ed.rank(props,d.cfg['cdf']):candidates.setdefault(q['op'],q)
    assert set(candidates)=={'grow','merge','prune','split'}
    models={'null':ed.warm(c.Train(*c.copy_pair(m,o),device=d.dev),w.to(d.dev),d,t)}
    info={};costs={};before=ed.length(m)
    for op,prop in candidates.items():
        if op!='grow' and not multi:continue
        a,b,_=ed.child(m,o,prop,d.name,t)
        post=ed.length(a);costs[op]=ed.penalty(before,post)
        models[op]=ed.warm(c.Train(a,b,d.dev),w.to(d.dev),d,t)
        info[op]=dict(id=prop['id'],K=post['K'],dc=post['dc'],penalty=costs[op],rank=prop['rank'],initial=c.state(models[op]))
    assert costs['grow']>0 and all(z.steps==t+20 for z in models.values()) and c.digest([m.pack(),o.pack()])==initial
    before0=evaluate(d,t,models,costs,ids)
    switches=G.event_map(d.edges,meta['clock'])
    event=G.first_pass(t,switches)
    window=set()
    if event:window={event['tau']+h-1 for h in P['horizons'] if event['tau']+h-1>=t}
    grid={t+k for k in (50,100,150,200)}
    end=max(grid|window);assert end<=3000
    outputs={};order=[];updates=20*len(models)
    for u in range(t,end+1):
        if u>t:
            x,H=d.online(u);assert H==rows[u-1]['order']
            x=x.to(d.dev);order.append(H)
            if u==t+201:models={k:model for k,model in models.items() if k in ('null','grow')}
            for model in models.values():
                st=model.update(x,d.name,u)
                if not torch.isfinite(st).all():raise FloatingPointError('Nonfinite candidate')
                updates+=1
        if u==t+100:late=evaluate(d,u,models,costs,ids)
        if u in grid|window:
            for k,tr in models.items():
                if k not in ('null','grow') and u not in grid:continue
                assert tr.steps==u+20
                dest=out/f'{k}_{u}.pt';c.checkpoint(dest,tr.m.pack())
                outputs.setdefault(u,{})[k]=c.sha(dest)
        if (u-t)%100==0:set_status(d.folder/'trial_now.json',case=d.case,t=t,followed=u-t,horizon=end-t)
    assert c.sha(snap)==meta['snapshots'][str(t)]['file_hash']
    assert updates==2*(20+end-t)+(660 if multi else 0)
    res=dict(lock=stamp,t=t,parent_sha=c.sha(snap),parent=initial,selected_by=assignments,early=before0,late=late,ops=info,outputs=outputs,
             order=c.digest(order),updates=updates,seconds=time.time()-begin,known=[n for n,j,_,_ in d.defs if j<=d.phase(t)])
    c.save(done,res)
    print('trained',d.name,d.case,t,assignments,updates,round(res['seconds'],2),flush=True)
    return res
def execute(f,s):
    assert shutil.disk_usage(ROOT).free>18*2**30
    d=Stream(f,s);home=d.folder
    print('begin',d.name,d.dev,flush=True)
    assert d.dev==('cpu' if d.ds=='controlled'else 'mps')
    root=c.read(home/'ready.json');assert root['lock']==locked()
    stamp=check_lock()
    total=sum(len(c.read(home/k/'parent.json')['snapshots'])for k in P['main'])
    updates=0;count=0;start=time.time();index={}
    for kind in P['main']:
        d.case=kind;path=home/kind
        assert c.sha(path/'parent.json')==root['units'][kind]
        meta=c.read(path/'parent.json')
        assert meta['edges']==d.edges and c.sha(path/'steps.json')==meta['steps_sha']
        rows=c.read(path/'steps.json')
        assert schedule(rows,f,s)==meta['clock']
        times=sorted(int(t)for t in meta['snapshots'])
        index[kind]={}
        for t in times:
            set_status(home/'trial_progress.json',case=kind,t=t,count=count,total=total,updates=updates,seconds=time.time()-start)
            r=perform(d,path,meta,t,rows,stamp);updates+=r['updates'];count+=1
            index[kind][t]=c.sha(path/'trial'/str(t)/'record.json')
        c.save(path/'trained.json',dict(lock=stamp,records=index[kind]))
    assert total==count
    set_status(home/'trial_progress.json',case='done',t=3000,count=count,total=total,updates=updates,seconds=time.time()-start)
    c.save(home/'trained.json',dict(lock=stamp,index=index,count=count,updates=updates,seconds=time.time()-start))
if __name__=='__main__':
    if sys.argv[1]=='lock':
        assert not (ROOT/'treatment_lock.json').exists()
        locked();c.save(ROOT/'treatment_lock.json',dict(files=signature(),time=time.strftime('%Y-%m-%d %H:%M:%S %z')))
    else:execute(sys.argv[1],int(sys.argv[2]))
