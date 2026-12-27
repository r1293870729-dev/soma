"""C vs C+, one full source / change / seed. Score only after all trajectories are sealed."""
import gc,tempfile,fcntl,sys,shutil
from shared import *
from statistics import fmean as mean
from cplus_rule import decide
import diagnostic as diag
GATES=('C','Cplus')
CLOCKS=('ema','periodic','random')
def lock_state():
    files=[ROOT/v for v in ('worker.py','cplus_rule.py','acceptance.py','admission.py','diagnostic.py','protocol.md','reference/worker.py','plan.json')]
    return dict(core=core_hash(),files=pin(files+sorted((ROOT/'calibration').glob('*/attention/calibration.json'))))
def matches(e,n,f,s):
    # Blind post-hoc comparators. Exclude pairs with overlapping trial windows.
    p,r=stream.G.matches(e,n,f,s)
    if n==2 and min(p[1]-p[0],r[1]-r[0])<=100:
        slots=stream.G.A['slots']
        legal=[(a,b)for a in e for b in e if stream.G.block(a)==0 and stream.G.block(b)==1 and b-a>100]
        if p[1]-p[0]<=100:
            p=list(min(legal,key=lambda q:sum(abs(t-mean(lim)) for t,lim in zip(q,slots))))
        if r[1]-r[0]<=100:
            r=list(random.Random(c.seed_for('legal-match',f,s)).choice(legal))
    assert all(len(z)==n and set(z)<=set(e)and(n<2 or z[1]-z[0]>100) for z in (p,r))
    return dict(periodic=p,random=r)
def marklist(d):
    return {t+h-1 for t in d.edges for h in P['horizons']}|{3000}
def clock(rows,ref,f,s):
    # R follows the actual deployed path. The gradient grid is shared and causal.
    return stream.online([dict(t=z['t'],g=a['g'],R=z['R']) for z,a in zip(rows,ref)],f,s)

class Group:
    def __init__(self,f,s,case,folder,tmp,notify):
        self.folder=folder; self.tmp=tmp;self.notify=notify
        self.d=d=Source(f,s);d.case=case
        self.cal=read(ROOT/'calibration'/f/'attention'/'calibration.json')
        assert self.cal['seed']==P['seed_fit'] and self.cal['source']==f and self.cal['model']=='attention'
        self.start=folder.parent/'prefix600.pt';self.meta=meta=read(folder.parent/'prefix600.json')
        assert meta['core']==core_hash() and meta['sha']==sha(self.start) and meta['device']==d.dev
        self.marks=marklist(d);assert min(d.edges)>600 and len(self.marks)==23
        tr,obs=restore(d,self.start)
        assert c.state(tr)==meta['state']
        self.cache={};self.paths={};self.fork=None
        from admission import anchor
        self.hold=anchor(d,tr)
    def point(self,name,t,tr):
        fn=(self.folder/(name+'.pt') if t==3000 else self.tmp/f'{name}_{t}.pt')
        diag.save_probe_model(fn,tr)
        return fn
    def branch(self,name,kind,targets):
        d=self.d;f=d.fam;s=d.seed;beg=time.time()
        parent=kind=='plain';adaptive=name in ('C_ema','Cplus_ema');warm=kind=='warm'
        first=601 if parent else targets[0]
        ref=self.meta['rows'] if parent else self.paths['plain']['rows']
        times=[];events=[];tx=None;reused=0
        if not parent and first in self.cache:
            mem=self.cache[first];rec=mem['record']
            active='null' if warm else rec['decision'][kind]
            tr,obs=restore(d,mem['states'][active])
            start=first+100
            assert tr.steps==start+20
            rows=mem['rows'][:];points=mem['points'].copy();times=[first]
            if not warm:events=[rec]
            if start in self.marks:points[start]=self.point(name,start,tr)
            reused=1
        else:
            assert not warm
            start=600 if parent else max(600,((first-1)//300)*300)
            tr,obs=restore(d,self.start if start==600 else self.tmp/f'jump{start}.pt')
            assert tr.steps==start
            if start==600:assert c.state(tr)==self.meta['state']
            rows=ref[:start]
            points={}if parent else {t:p for t,p in self.paths['plain']['points'].items() if t<=start}
        assert len(rows)==start
        self.notify(name,start,3000,attempt=len(times))
        for t in range(start+1,3001):
            if tx is None:row=stream.step(d,tr,obs,t)
            else:
                x,h=d.online(t)
                vals,res=six.step_arms(tx,x.to(d.dev),d.name,t)
                now=obs.update(res)
                row=dict(t=t,R=now['ema_R'],g=vals[1],mse=vals[2],J=vals[0],order=h)
            rows.append(row)
            if not parent:assert row['order']==ref[t-1]['order']
            if tx is not None and t==tx.t+100:
                note=decide(d,tx,t,self.hold,self.cal)
                events.append(note)
                if len(times)==1:
                    assert first not in self.cache
                    states={}
                    for op in sorted({'null',*note['decision'].values()}):
                        p=self.tmp/f'resume_{first}_{op}.pt'
                        save_state(p,tx.arms[op],obs);states[op]=p
                    self.cache[first]=dict(record=note,states=states,rows=rows[:],points=points.copy())
                    if name=='C_ema':
                        self.fork=note
                tr=tx.arms[note['decision'][kind]]
                tx=None
            if parent and t%300==0 and t<=2400:save_state(self.tmp/f'jump{t}.pt',tr,obs)
            if t in self.marks:points[t]=self.point(name,t,tr)
            due=False
            if not parent and first<=t<=2600 and t%10==0 and len(times)<2:
                if adaptive:
                    q=clock(rows,ref,f,s)['requests']['ema50']
                    assert times==[v for v in q if v<t]
                    due=t in q
                else:due=t in targets
            if due:
                assert tx is None and (not times or t-times[-1]>100)
                if not times:assert t==first
                times.append(t);self.notify(name,t,3000,request=t,attempt=len(times))
                if warm:
                    x,_=d.role('warm',t,256)
                    tr=six.warm(tr,x.to(d.dev),d,t)
                else:
                    tx=six.begin(d,t,tr);tr=tx.arms['null']
            if t%50==0:self.notify(name,t,3000,attempt=len(times),accepted=[r['decision'][kind]for r in events])
        assert tx is None and len(rows)==3000 and set(points)==self.marks
        assert tr.steps==3000+20*len(times) and (warm or len(events)==len(times))
        details=clock(rows,rows if parent else ref,f,s)
        if not parent:assert times==(details['requests']['ema50']if adaptive else targets)
        assert all(math.isfinite(z[k]) for z in rows for k in ('J','mse','g'))
        assert all(z['R'] is None if z['t']<=20 else math.isfinite(z['R']) for z in rows)
        info=op4.length(tr.snapshot()[0])
        duration=time.time()-beg
        write(self.folder/(name+'.json'),dict(rows=rows,events=events,requests=times,clock=details,
                     structure=info,kind=kind,first_reused=reused,seconds=duration))
        print('sealed',d.name,d.case,name,times,[e['decision'][kind]for e in events],round(duration,1),flush=True)
        return dict(rows=rows,events=events,requests=times,points=points,clock=details,structure=info,kind=kind,
                    run=name,seconds=duration,model_sha=sha(points[3000]))
    def add(self,name,gate,targets):
        if not targets:
            self.paths[name]=self.paths['plain'];return
        adaptive=name in ('C_ema','Cplus_ema')
        for prev,path in self.paths.items():
            if prev=='plain':continue
            iswarm=prev.startswith('warm_')
            if gate!='warm' and iswarm:continue
            if adaptive:
                if prev not in ('C_ema','Cplus_ema'):continue
                if path['requests'][:1]!=targets:continue
            elif path['requests']!=targets:continue
            # Identical data, identical warm schedule and identical deployed edits at every request.
            if gate=='warm':
                ok=iswarm or all(e['decision'][path['kind']]=='null'for e in path['events'])
            else:ok=all(e['decision'][gate]==e['decision'][path['kind']]for e in path['events'])
            if ok:
                self.paths[name]=path;return
        self.paths[name]=self.branch(name,gate,targets)
    def run(self):
        d=self.d;paths=self.paths
        paths['plain']=ref=self.branch('plain','plain',[])
        grid=ref['clock']['eligible'];start=ref['clock']['requests']['ema50'][:1]
        for g in GATES:
            self.add(g+'_ema',g,start)
            ema=paths[g+'_ema']
            assert ema['requests']==ema['clock']['requests']['ema50']
            ctrl=matches(grid,len(ema['requests']),d.fam,d.seed)
            for name,times in ctrl.items():
                self.add(g+'_'+name,g,times)
                assert paths[g+'_'+name]['requests']==times
            assert len({len(paths[g+'_'+k]['requests'])for k in CLOCKS})==1
        for g in GATES:
            for k in CLOCKS:
                name=g+'_'+k
                self.add('warm_'+name,'warm',paths[name]['requests'])
                assert paths['warm_'+name]['requests']==paths[name]['requests']
        assert len(paths)==13
        if start:
            a,b=[paths[k+'_ema']['events'][0]for k in GATES]
            assert a==b==self.fork and a['request']==start[0]
        else:assert self.fork is None
        sealed={k:dict(path=v['run'],sha=sha(self.folder/(v['run']+'.json')),model=v['model_sha'])for k,v in paths.items()}
        write(self.folder/'locked_paths.json',sealed)
        forks=dict(status='no_extra_forks',branches={},updates=0)
        write(self.folder/'locked_forks.json',forks)
        return sealed,forks
    def score(self,forks):
        from readout4 import Probe
        d=self.d;p=Probe(d);paths=self.paths
        total=len({v['run']for v in paths.values()})*23
        self.notify('probe',0,total)
        out={};seen={};n=0
        for k,v in paths.items():
            if v['run'] in seen:out[k]=seen[v['run']];continue
            samples=[]
            for t,path in sorted(v['points'].items()):
                pred=p.score(c.fileload(path),t)
                assert pred['t']==t and len(pred['tasks'])==sum(j<=d.phase(t)for _,j,_,_ in d.defs)
                ba=mean(pred['tasks'].values());assert 0<=ba<=100
                samples.append(dict(**pred,mean_ba=ba));n+=1
                if n%5==0 or n==total:self.notify('probe',n,total)
            assert len(samples)==23 and samples[-1]['t']==3000
            after=[mean(z['mean_ba'] for z in samples if tau<=z['t']<tau+500)for tau in d.edges]
            seen[v['run']]=out[k]=dict(samples=samples,changes=after,primary=mean(after),final=samples[-1]['mean_ba'])
        assert n==total
        fs=forks
        c.save(self.folder/'head_audit.json',dict(pools=p.poolhash,heads=p.info))
        return out,fs
    def summary(self,lock,scored,fs,elapsed):
        d=self.d
        z=dict(lock=c.digest(lock),source=d.fam,dataset=d.ds,seed=d.seed,case=d.case,arch='attention',
              device=d.dev,initial=self.meta['initial'],prefix=self.meta['state'],edges=d.edges,scored=scored,
              policies={},forks=fs,elapsed=elapsed,finished=time.time(),unique=len({x['run']for x in self.paths.values()}))
        for k,v in self.paths.items():
            gate=k.split('_')[0];warm=gate=='warm'
            points=[sum(y['mse'] for y in v['rows'][t-1:t+499])/500 for t in d.edges]
            assert len(points)==2 and all(math.isfinite(x) for x in points)
            ops=['null']*len(v['requests'])if warm else [h['decision'][gate]for h in v['events']]
            extra=20*len(v['requests'])if warm else sum(h['updates']-100 for h in v['events'])
            z['policies'][k]=dict(run=v['run'],raw_mse=mean(points),mse_by_change=points,requests=v['requests'],outcomes=ops,accepted=sum(a!='null'for a in ops),
                 extra=extra,updates=3000+extra,final=v['structure'],physical_seconds=v['seconds'],model_sha=v['model_sha'])
            if gate in GATES and not any(a!='null'for a in ops):
                assert scored[k]==scored['warm_'+k]
        return z
def run_group(f,s,case,arch):
    assert s in P['seeds'] and case in P['main'] and arch=='attention' and f in P['sources']
    require_core();lock=read(ROOT/'policy_lock.json');assert lock==lock_state()
    folder=key(f,s,arch)/case;folder.mkdir(parents=True,exist_ok=True)
    start=time.time()
    def notify(phase,t,goal,**kw):
        progress(folder/'progress.json',phase=phase,t=t,goal=goal,elapsed=time.time()-start,**kw)
    with (folder/'worker.lock').open('a')as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=folder/'result.json'
        if result.exists():assert read(result)['lock']==c.digest(lock);return
        notify('start',0,3000)
        with tempfile.TemporaryDirectory(dir=folder,prefix='snap_')as tmp:
            group=Group(f,s,case,folder,Path(tmp),notify)
            sealed,forks=group.run()
            scored,fs=group.score(forks)
            assert sealed==read(folder/'locked_paths.json')and forks==read(folder/'locked_forks.json')
            assert lock_state()==lock
            write(result,group.summary(lock,scored,fs,time.time()-start))
        notify('done',3000,3000)
        print('complete',f,s,case,round(time.time()-start,2),flush=True)
if __name__=='__main__':
    import prefix
    f,s,case,arch=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4]
    assert read(ROOT/'policy_lock.json')==lock_state()
    home=key(f,s,arch);home.mkdir(parents=True,exist_ok=True)
    with (home/'prefix.lock').open('a')as h:
        fcntl.flock(h,fcntl.LOCK_EX)
        for n in (128,600):prefix.run(f,s,arch,n)
    run_group(f,s,case,arch)
