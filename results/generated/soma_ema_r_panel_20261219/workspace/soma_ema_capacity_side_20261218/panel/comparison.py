"""Read-only joins for the side panel. Every rate starts with a source, a seed and an observed transition."""
from collections import defaultdict
from pathlib import Path
from statistics import fmean,median
import csv,json,hashlib

HERE=Path(__file__).resolve().parent
TOP=HERE.parent.parent
COMMON=TOP/'soma_ema_common_20261216'
P3=TOP/'soma_ema_p3_20261218'/'reports'
REC=TOP/'soma_ema_recovery_20261218'/'reports'
ARMS=['ema_R','periodic','random']
DOMAINS=['controlled','dsprites','shapes3d','cifar']
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def obj(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def near(u,v):
    assert abs(float(u)-float(v))<1e-8,(u,v)
def group(rows,fields):
    out=defaultdict(list)
    for r in rows:out[tuple(r[k] for k in fields.split())].append(r)
    return out
def output(name,rows):
    path=HERE/name
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='')as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(path)
def pack_old(D):
    fixed=[r for r in read(COMMON/'reports/trajectories.csv') if r['mode']=='fixed']
    event=group([r for r in read(COMMON/'reports/events.csv') if r['mode']=='fixed'],'split family seed arm')
    assert len(fixed)==len(event)==225
    rows=read(P3/'trajectories.csv')
    assert len(rows)==297
    assert all(x['rule']=='up100' and float(x['lambda_P3'])==.00016 for x in rows)
    p3tot=group(read(P3/'summary.csv'),'sample dataset arm')
    fixtot=group([r for r in read(COMMON/'reports/summary.csv')if r['mode']=='fixed'],'split dataset arm')
    screen=read(P3/'screen.csv')
    assert len(screen)==24 and sum(x['state']=='qualified'for x in screen)==2
    proof=group(read(REC/'replay_proofs.csv'),'source seed method')
    assert len(proof)==180
    for z in rows:
        if z['sample']=='used':
            entry,=proof[z['source'],z['seed'],z['method']]
            assert z['model']==entry['model']==entry['original_model'] and entry['log_hash']==z['trajectory_sha256']
            assert entry['matched_steps']=='3000'
    budgets={}
    for r in fixed:
        p=COMMON/r['path']
        raw=obj(p);probe=obj(p.with_name('probe_'+p.name))
        assert raw['model']==probe['model']==r['digest'] and sha(p)==probe['raw_sha']
        assert len(raw['rows'])==3000 and len(raw['edits'])==2 and r['dim']=='10'
        assert all(e['grow'] and e['cut']==0 for e in raw['edits'])
        es=event[r['split'],r['family'],r['seed'],r['arm']]
        assert len(es)==2 and [int(e['t']) for e in es]==[e['t']for e in raw['edits']]
        assert all(e['t']=='1650'and r['dataset']=='cifar'and e['index']=='1'for e in es if e['reason']=='deadline')
        assert sum(e['reason']=='deadline'for e in es)==int(r['deadlines'])
        near(r['BA'],probe['BA'])
        for task in D['classes'][r['dataset']]:near(probe['tasks'][task],r[task])
    comp=[]
    for name,side,is_fixed in [('dev','dev',False),('used','used',False),('fixedDev','dev',True),('fixedCheck','check',True),('fresh','fresh',False)]:
        if is_fixed:D['hist'][name]={}
        sel=[r for r in (fixed if is_fixed else rows) if r['split'if is_fixed else'sample']==side]
        by=group(sel,'dataset seed '+('arm' if is_fixed else 'method'))
        idset=list(range(9001,9004) if side=='dev' else range(48101,48113) if side=='fresh' else range(26301,26313))
        dataset_list=['controlled']if name=='fresh' else DOMAINS
        budgets[name]={}
        for ds in dataset_list:
            tasks=D['classes'][ds];n=len(idset)
            mat={t:{}for t in tasks}
            for s in idset:
                for t in tasks:
                    mat[t][s]=[fmean(float(r[t])for r in by[ds,str(s),a])for a in ARMS]
                for a in ARMS:
                    rr=by[ds,str(s),a]
                    assert len(rr)==(2 if ds=='controlled'else 1)
                    for r in rr:near(r['BA'],fmean(float(r[t])for t in tasks))
            if is_fixed:D['hist'][name][ds]=mat
            else:
                for t,v in mat.items():
                    for s,z in v.items():
                        for i,y in enumerate(z):near(y,D['hist'][name][ds][t][s][i])
            score=[[fmean(mat[t][s][i]for t in tasks)for i in range(3)]for s in idset]
            means=[fmean(z[i]for z in score)for i in range(3)]
            for i,a in enumerate(ARMS):
                o,=(fixtot if is_fixed else p3tot)[side,ds,a]
                near(means[i],o['BA'if is_fixed else 'ba'])
            sub=[r for r in sel if r['dataset']==ds and r['arm'if is_fixed else'method']=='ema_R']
            count=tuple(sum(int(r[kk])for r in sub)for kk in ['requests'if is_fixed else'N','accepted'])
            ddl=sum(int(r['deadlines'])for r in sub)if is_fixed else 0
            budgets[name][ds]=[*count,ddl]
            comp.append(dict(group=name,rule='forced_two'if is_fixed else'P3_0.00016',dataset=ds,seeds=n,seed_first=idset[0],seed_last=idset[-1],ema_R=means[0],periodic=means[1],random=means[2],margin=means[0]-max(means[1:]),strict_first=sum(z[0]>max(z[1:])+1e-9 for z in score),ema_requests=count[0],ema_accepts=count[1],ema_deadlines=ddl))
    assert [sum(r['margin']>1e-9 for r in comp if r['group']==k)for k in budgets]==[4,0,4,1,0]
    D['requests']=budgets
    output('terminal_comparison.csv',comp)
def classify(points,h):
    # Two successive regular 50-step observations in each direction.
    d=r=None
    for k in range(100,501,50):
        if d is None and min(points[k],points[k-50])>h:d=k
        if d is not None and k>=d+100 and max(points[k],points[k-50])<=h:
            r=k;break
    return (0 if d is None else 2 if r is None else 1,d,r)
def pack_rates(D):
    obs=group(read(REC/'measured.csv'),'dataset source seed stage method')
    states=group(read(REC/'states.csv'),'dataset source seed stage method threshold')
    assert len(obs)==360 and len(states)==1080
    data={};grid=[0,1,*range(50,501,50)]
    for (ds,f,s,j,m),g in obs.items():
        vs=sorted(g,key=lambda r:int(r['k']))
        gap={int(x['k']):float(x['gap']) for x in vs}
        assert list(gap)==grid and gap[0]==0
        ident=f+'_'+s+'_'+j
        row=data.setdefault(ident,dict(id=ident,d=ds,f=f,s=int(s),j=int(j),tau=int(vs[1]['t']),g=[None]*3,diag={}))
        assert all(int(x['t'])==row['tau']-1+int(x['k']) for x in vs)
        i=ARMS.index(m);row['g'][i]=list(gap.values())
        for h in [1,2,5]:
            raw,=states[ds,f,s,j,m,str(h)]
            status,d,r=classify(gap,h)
            assert raw['state']==['no_sustained_drop','recovered','censored'][status]
            assert [int(raw[k])if raw[k]else None for k in ['confirm','recovered_at','lag']]==[d,r,r-d if r else None]
            row['diag'].setdefault(h,[None]*3)[i]=[status,d,r]
    assert len(data)==120
    D['episodes']=sorted(data.values(),key=lambda row:(DOMAINS.index(row['d']),row['s'],row['f'],row['j']))
    D['grid']=grid
    ref=group(read(REC/'sensitivity.csv'),'dataset threshold method')
    detail=[]
    for h in [1,2,5]:
        for j in ['all','2','3']:
            for ds in ['all',*DOMAINS]:
                window=[r['diag'][h]for r in data.values()if ds in ('all',r['d'])and j in ('all',str(r['j']))]
                common=[row for row in window if all(t[1]for t in row)]
                complete=[row for row in common if all(t[2]for t in row)]
                for i,m in enumerate(ARMS):
                    n=len(window);drop=sum(bool(x[i][1])for x in window)
                    ended=[x[i][2]for x in window if x[i][2]]
                    done=len(ended);rec=sum(bool(x[i][2])for x in common)
                    med=median(ended) if ended else None
                    if j=='all':
                        reference,=ref[ds,str(h),m]
                        assert [n,n-drop,done,drop-done]==[int(reference[k])for k in ('N','no_drop','recovered','censored')]
                        if med is not None:near(med,reference['median_rec'])
                    detail.append(dict(dataset=ds,enter_stage=j,threshold_pp=h,method=m,switches=n,no_confirmed_drop=n-drop,confirmed_drop=drop,recovered=done,unresolved=drop-done,conditional_recovery_pct=100*done/drop if drop else None,median_recovery_step=med,common_drop=len(common),recovered_on_common=rec,all_three_recovered=len(complete)))
    assert len(detail)==135
    output('task_recovery_rates.csv',detail)
def extend(D):
    pack_old(D)
    pack_rates(D)

