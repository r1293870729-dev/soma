"""Reconstruct the locked unit of analysis before comparing policies. No training imports."""
from audit_cg import ROOT,read,verify_file,P,SETTINGS,T,RULES,mean,sha
from statistics import median
import clock_check
import time,os,math,io,csv,json,traceback
DS={'controlled':'controlled','cifar':'CIFAR / CIFAR-C','dsprites':'dSprites','shapes3d':'Shapes3D'}
SOURCE={f:('controlled' if f in P['sources'][:2] else f)for f in P['sources']}
CASES={'abrupt':'突变','gradual':'渐变'}
TN=dict(ema='EMA-R',periodic='定期',random='随机')
OP=dict(grow='扩维',split='拆分',merge='合并',prune='裁剪',add='加边',remove='删边',null='不编辑')
LABEL={'plain':'完全不编辑',**{g+'_'+k:g+' · '+v for g in RULES for k,v in TN.items()}}
LABEL.update({'warm_'+k:'只预热 · '+v for k,v in list(LABEL.items())if k!='plain'})
STATS=['G_periodic','G_random','plain','warm_G_ema','C_ema']
EPS=P['tie_pp']
OUT=ROOT/'reports'
OUT.mkdir(exist_ok=True)
def save(p,v):
    tmp=p.with_suffix('.tmp'+str(os.getpid()))
    tmp.write_text(v);tmp.replace(p)
def dump(p,d):save(p,json.dumps(d,ensure_ascii=False,allow_nan=False,separators=(',',':')))
def csvout(name,rows):
    x=io.StringIO(); w=csv.DictWriter(x,fieldnames=list(rows[0]) if rows else ['awaiting_data'])
    w.writeheader();w.writerows(rows)
    save(OUT/(name+'.csv'),'\ufeff'+x.getvalue())
def load(p):
    try:return read(p)
    except (OSError,ValueError):return {}
def opp(d):return [f for f in SOURCE if SOURCE[f]==d]
def win(a,b):return int(a-b>EPS)-int(b-a>EPS)
def trial_key(r):return (r['source'],r['seed'],r['case'])
def identity(r):return {k:r[k]for k in ('dataset','source','seed','case')}
def winner(v,g):
    top=max(v[g+'_'+k]for k in T)
    leaders=[m for m in T if win(top,v[g+'_'+m])==0]
    return leaders[0]if len(leaders)==1 else 'tie'
def vote(d,s,records):
    want={(f,s,k)for f in opp(d) for k in P['main']}
    if {trial_key(r)for r in records}!=want or len(records)!=len(want):return None
    assert all(r['dataset']==d for r in records)
    v={k:mean(r['scored'][k]['primary']for r in records)for k in SETTINGS}
    row=dict(dataset=d,seed=s,conditions=len(records),**v)
    for g in RULES:
        a=g+'_ema'
        row[g+'_winner']=winner(v,g)
        row[g+'_N']=sum(len(r['policies'][a]['requests'])for r in records)
        row[g+'_strongest_difference']=v[a]-max(v[g+'_periodic'],v[g+'_random'])
        for k in [g+'_periodic',g+'_random','plain','warm_'+a]+(['C_ema']if g=='G'else []):
            row[a+'_minus_'+k]=v[a]-v[k]
        row[g+'_all_win']=int(row[g+'_winner']=='ema' and min(win(v[a],v[k])for k in ('plain','warm_'+a))>0)
        if row[g+'_N']==0:assert row[g+'_winner']=='tie'
    return row
def wtl(v,g,k):
    x=[row[g+'_ema']-row[k]for row in v];cnt=[sum(win(z,0)==i for z in x)for i in (1,0,-1)]
    return dict(W=cnt[0],T=cnt[1],L=cnt[2],effective=cnt[0]+cnt[2],median_pp=median(x)if x else None)
def sign(n,w):return sum(math.comb(n,j)for j in range(w,n+1))/2**n
def holm(rows):
    adj=0
    for i,a in enumerate(sorted(rows,key=lambda t:t['p'])):
        adj=max(adj,min(1,(len(rows)-i)*a['p']));a['p_holm']=adj
def summarize(rows,errors):
    votes=[];info={};tests=[]
    for d in DS:
        a=[r for r in rows if r['dataset']==d]
        v=[vote(d,s,[r for r in a if r['seed']==s])for s in P['seeds']]
        v=[r for r in v if r]
        votes+=v
        info[d]=dict(done=len(a),goal=24*len(opp(d)),paired=len(v),rules={},candidates={})
        for g in RULES:
            stat=info[d]['rules'][g]={}
            counts={k:sum(z[g+'_winner']==k for z in v)for k in (*T,'tie')}
            assert sum(counts.values())==len(v)
            stat.update(counts,all_win=sum(z[g+'_all_win']for z in v),no_request=sum(z[g+'_N']==0 for z in v))
            stat['mean']={k:mean(z[k]for z in v)for k in [g+'_'+t for t in T]+['plain','warm_'+g+'_ema']}if v else {}
            stat['comparisons']={k:wtl(v,g,k)for k in [g+'_periodic',g+'_random','plain','warm_'+g+'_ema']+(['C_ema']if g=='G'else [])}
            for k,result in stat['comparisons'].items():
                if g=='G':tests.append(dict(dataset=d,reference=k,**result))
    if len(votes)==len(DS)*12 and not errors:
        assert len(tests)==20
        for x in tests:x['p']=sign(x['effective'],x['W'])
        holm(tests)
    return info,votes,tests
def details(p,r,z):
    # Reopen full trajectory logs once per verified group. Cache compact candidate metadata.
    f=p.parent/'candidate_summary.json'
    v=load(f)
    if v.get('hash')==z['sha'] and v.get('rev')==3:return v
    all_events=[];raw={};alarms=[];base=read(p.parent/'plain.json')
    for k in SETTINGS[1:7]:
        a=r['policies'][k];g=k[0]
        if a['run']not in raw:raw[a['run']]=read(p.parent/(a['run']+'.json'))
        if k.endswith('_ema'):
            alarms.extend(dict(**identity(r),policy=k,**e)for e in clock_check.verify(base,raw[a['run']],r['source'],a['requests']))
        for i,e in enumerate(raw[a['run']]['events']):
            for op,y in e['candidates'].items():
                b=y['nomination'];q=y['confirm']
                j=b['J']['delta']+b['J']['se']
                row=dict(**identity(r),policy=k,request=i+1,step=e['request'],op=op,position=y['proposal']['id'],
                        J_margin=j,G_eligible=int(j>=0),rank=b['repr']['delta']-b['repr']['se'],
                        nomination=e['nominees'][g]or 'none',passes=int(y['legacy']['passes']),
                        P3=y['cost'],confirm_repr=q['repr']['delta']-q['repr']['se'],
                        confirm_J=q['J']['delta']+q['J']['se']-y['cost'],deployed=e['decision'][g])
                all_events.append(row)
    fork=read(p.parent/'locked_forks.json')
    out=dict(hash=z['sha'],rev=3,events=all_events,alarms=alarms,diagnostic_seconds=fork.get('seconds',0),alts={k:x['id']for k,x in fork.get('alternatives',{}).items()})
    dump(f,out);return out
def collect():
    rows=[];errors=[];metadata={};audits={}
    for p in sorted((ROOT/'runs').glob('*/*/*/result.json')):
        try:
            z=verify_file(p);r=read(p)
            assert r['dataset']==SOURCE[r['source']] and trial_key(r)not in metadata
            assert str(p.parent.relative_to(ROOT))==f"runs/{r['source']}_{r['seed']}/attention/{r['case']}"
            assert sha(p)==z['sha']
            info=details(p,r,z)
            metadata[trial_key(r)]=info;audits[trial_key(r)]=z
            r['link']=str(p.relative_to(ROOT));rows.append(r)
        except Exception as e:errors.append([str(p.relative_to(ROOT)),traceback.format_exc()[-500:]])
    rows.sort(key=lambda r:(r['seed'],P['sources'].index(r['source']),P['main'].index(r['case'])))
    return rows,errors,metadata,audits
def exports(rows,meta,summary,votes,tests):
    ledger=[];scores=[];events=[];probes=[];branches=[];conditions=[]
    for r in rows:
        ident=identity(r);m=meta[trial_key(r)];events+=m['events']
        conditions.append(dict(**ident,first=r['edges'][0],second=r['edges'][1],device=r['device'],seconds=r['elapsed'],
                              unique=r['unique'],diagnostic_updates=r['forks'].get('updates',0),diagnostic_seconds=m['diagnostic_seconds'],
                              **{k:r['scored'][k]['primary']for k in SETTINGS}))
        for k in SETTINGS:
            a=r['policies'][k];b=r['scored'][k];fin=a['final']
            ledger.append(dict(**ident,policy=k,underlying_run=a['run'],primary=b['primary'],first=b['changes'][0],second=b['changes'][1],
                      final=b['final'],requests=len(a['requests']),steps='|'.join(map(str,a['requests'])),accepted=a['accepted'],
                      outcomes='|'.join(a['outcomes']),K=fin['K'],E=fin['E'],dc=fin['dc'],total_dim=fin['dc']+4,
                      edges=json.dumps(fin['edges']),logical_extra_updates=a['extra'],physical_path_s=a['physical_seconds'] if a['run']==k else '',
                      model_sha=a['model_sha']))
            for i,u in enumerate(b['samples']):
                probes.append(dict(**ident,policy=k,transition=i//11+1 if i<22 else 'final',after=P['horizons'][i%11]if i<22 else '',
                            t=u['t'],ba=u['mean_ba'],tasks=json.dumps(u['tasks'],ensure_ascii=False),model_sha=u['model']))
        fr=r['forks']
        for k,a in fr['by_arm'].items():
            branches.append(dict(**ident,step=fr['request'],arm=k,pool=fr['pool'],C=fr['decisions']['C'],G=fr['decisions']['G'],
                            ba=a['ba'],gain_vs_null=a['gain'],default_minus_alt=a.get('default_minus_alt',''),
                            alt_position=m['alts'].get(k,''),task_gain=json.dumps(a['task_gain']),
                            **{'ba_'+str(x['offset']):x['ba']for x in a['measurements']}))
    csvout('alarms',[w for r in rows for w in meta[trial_key(r)]['alarms']])
    for name,vals in [('conditions',conditions),('policies',ledger),('seed_votes',votes),('probes',probes),
                      ('nomination',events),('forks',branches),('comparisons',tests)]:
        csvout(name,vals)
