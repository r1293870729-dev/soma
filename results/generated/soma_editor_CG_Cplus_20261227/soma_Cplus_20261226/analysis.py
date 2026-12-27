"""Read the new sealed result files only. No training modules, labels or environment changes."""
from audit import ROOT,P,SETTINGS,T,RULES,read,verify_file,mean,sha
from pathlib import Path
import time,math,statistics,os,io,csv,json,traceback
DIR=ROOT/'reports'
DATA={'controlled':'controlled','cifar':'CIFAR / CIFAR-C','dsprites':'dSprites','shapes3d':'Shapes3D'}
D={s:'controlled' if i<2 else s for i,s in enumerate(P['sources'])}
CASE={'abrupt':'突变','gradual':'渐变'}
NAME={'C':'C','Cplus':'C+'}
TIME={'ema':'EMA-R','periodic':'定期','random':'随机','tie':'并列'}
EPS=P['tie_pp']
def load(p):
    try:return read(p)
    except (FileNotFoundError,ValueError):return {}
def write(path,text):
    z=path.with_suffix('.writing'+str(os.getpid()))
    z.write_text(text)
    z.replace(path)
def dump(p,v):write(p,json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':')))
def emit(name,rows):
    h=io.StringIO()
    if rows:
        w=csv.DictWriter(h,list(rows[0]))
        w.writeheader()
        for x in rows:w.writerow(x)
    else:h.write('awaiting_complete_pairs\n')
    write(DIR/(name+'.csv'),'\ufeff'+h.getvalue())
def identity(r):return {k:r[k]for k in ('dataset','source','seed','case')}
def parts(d):return [f for f,v in D.items()if v==d]
def task_metrics(s):
    t=s['samples'][-1]['tasks']
    return {k:mean(x['tasks'][k]for x in s['samples'][:-1]if k in x['tasks'])for k in t}
def sign(t):return int(t>EPS)-int(t<-EPS)
def rank(v,g):
    vals={i:v[g+'_'+i]for i in T};top=max(vals.values())
    names=[k for k in T if abs(top-vals[k])<=EPS]
    return names[0]if len(names)==1 else 'tie'
def comparisons(x):
    return dict(delta=x['Cplus_ema']-x['C_ema'],
       vs_periodic=x['Cplus_ema']-x['Cplus_periodic'],vs_random=x['Cplus_ema']-x['Cplus_random'],
       vs_warm=x['Cplus_ema']-x['warm_Cplus_ema'],vs_plain=x['Cplus_ema']-x['plain'],
       margin_gain=(x['Cplus_ema']-max(x['Cplus_periodic'],x['Cplus_random']))-(x['C_ema']-max(x['C_periodic'],x['C_random'])))
def condition(p):
    verified=verify_file(p)
    assert verified['sha']==sha(p)
    r=read(p)
    assert D[r['source']]==r['dataset']
    assert p==ROOT/'runs'/f"{r['source']}_{r['seed']}"/'attention'/r['case']/'result.json'
    rec=identity(r)
    cache=p.parent/'schedule_audit.json'
    m=load(cache)
    if m.get('source_hash')!=verified['sha']:
        logs={};events=[]
        for key in SETTINGS[1:7]:
            pol=r['policies'][key]
            if pol['run']not in logs:
                logs[pol['run']]=read(p.parent/(pol['run']+'.json'))['events']
            for i,e in enumerate(logs[pol['run']]):
                k=e['nominees']['C']
                if not k:continue
                met=e['candidates'][k]['assessment']
                events.append(dict(**rec,policy=key,step=e['request'],nth=i+1,choice=k,
                       verdict=pol['outcomes'][i],**met))
        m=dict(source_hash=verified['sha'],events=events)
        dump(cache,m)
    r['file']=str(p.relative_to(ROOT))
    return r,m['events']
def load_all():
    rows=[];hist=[];fail=[]
    for p in sorted((ROOT/'runs').glob('*/*/*/result.json')):
        try:r,events=condition(p)
        except Exception:
            fail.append([str(p.relative_to(ROOT)),traceback.format_exc()[-400:]])
            continue
        rows.append(r);hist.extend(events)
    rows.sort(key=lambda r:(r['seed'],P['sources'].index(r['source']),P['main'].index(r['case'])))
    return rows,hist,fail
def complete(rows,d,s):
    a=[r for r in rows if r['dataset']==d and r['seed']==s]
    need={(f,t)for f in parts(d)for t in P['main']}
    if {(r['source'],r['case'])for r in a}!=need:return []
    assert len(a)==len(need)
    return a
def vote(a):
    seed=a[0]['seed'];d=a[0]['dataset']
    vals={k:mean(r['scored'][k]['primary']for r in a)for k in SETTINGS}
    row=dict(dataset=d,seed=seed,n=len(a),**vals,**comparisons(vals))
    for g in RULES:
        k=g+'_ema'
        row[g+'_winner']=rank(vals,g)
        row[g+'_beats_four']=int(row[g+'_winner']=='ema' and min(vals[k]-vals['warm_'+k],vals[k]-vals['plain'])>EPS)
        for key in ('ema','periodic','random'):
            t=g+'_'+key
            row[t+'_N']=sum(len(r['policies'][t]['requests'])for r in a)
            row[t+'_accepted']=sum(r['policies'][t]['accepted']for r in a)
            row[t+'_mse']=mean(r['policies'][t]['raw_mse']for r in a)
        row[k+'_final']=mean(r['scored'][k]['final']for r in a)
    row['delta_mse']=row['Cplus_ema_mse']-row['C_ema_mse']
    return row
def wtl(values):
    d=[sign(x)for x in values]
    return [d.count(i)for i in [1,0,-1]]
def summarize(rows):
    votes=[];details=[];summary={}
    for d in DATA:
        group=[r for r in rows if r['dataset']==d]
        v=[];paired=[]
        for s in P['seeds']:
            a=complete(rows,d,s)
            if not a:continue
            v.append(vote(a));paired+=a
            def add(label,sub,fn):
                u={k:mean(fn(r['scored'][k])for r in sub)for k in SETTINGS}
                details.append(dict(dataset=d,seed=s,part=label,**u,**comparisons(u)))
            for case in P['main']:add(CASE[case],[r for r in a if r['case']==case],lambda q:q['primary'])
            for i in [0,1]:add(f'切换 {i+1}',a,lambda q:q['changes'][i])
            if d=='controlled':
                for src in parts(d):add(src,[r for r in a if r['source']==src],lambda q:q['primary'])
            for name in a[0]['scored']['plain']['samples'][-1]['tasks']:
                add(name,a,lambda q:task_metrics(q)[name])
            add('末步 BA',a,lambda q:q['final'])
        votes.extend(v)
        z=summary[d]=dict(n=len(group),goal=len(parts(d))*len(P['main'])*len(P['seeds']),seeds=len(v),paired=len(paired))
        if not v:continue
        z['results']={k:mean(y[k]for y in v) for k in v[0]if k not in ('n','seed','dataset','C_winner','Cplus_winner')}
        z['tables']={}
        for g in RULES:
            z['tables'][g]=dict(first=[sum(y[g+'_winner']==k for y in v)for k in (*T,'tie')],
                beats_four=sum(y[g+'_beats_four']for y in v),
                timing={k:dict(n=sum(len(r['policies'][g+'_'+k]['requests'])for r in paired),
                    accepted=sum(r['policies'][g+'_'+k]['accepted']for r in paired),
                    extra=sum(r['policies'][g+'_'+k]['extra']for r in paired),
                    dim=mean(r['policies'][g+'_'+k]['final']['dc']+4 for r in paired)) for k in T})
        z['win']={k:wtl([y[k]for y in v])for k in ['delta','vs_periodic','vs_random','vs_plain','vs_warm']}
        z['mse_pct']=100*z['results']['delta_mse']/z['results']['C_ema_mse']
    return summary,votes,details
def export(rows,hist,votes,details):
    ledger=[];points=[]
    for r in rows:
        for k in SETTINGS:
            s=r['scored'][k];f=r['policies'][k];a=f['final']
            ledger.append(dict(**identity(r),policy=k,primary=s['primary'],change1=s['changes'][0],change2=s['changes'][1],
             end=s['final'],window_mse=f['raw_mse'],N=len(f['requests']),accepted=f['accepted'],schedule='|'.join(map(str,f['requests'])),
             outcomes='|'.join(f['outcomes']),extra_updates=f['extra'],nodes=a['K'],edges=a['E'],latent=a['dc']+4,
             actual_path=f['run'],actual_seconds=f['physical_seconds']if f['run']==k else '',model_sha=f['model_sha']))
            for i,x in enumerate(s['samples']):
                points.append(dict(**identity(r),policy=k,step=x['t'],window=i//11+1 if i<22 else 'final',BA=x['mean_ba'],tasks=json.dumps(x['tasks'])))
    for k,seq in [('policies',ledger),('samples',points),('decisions',hist),('seeds',votes),('per_task',details)]:emit(k,seq)
if __name__=='__main__':
    rows,hist,fail=load_all();print(len(rows),len(hist),fail[:1])
    info,v,t=summarize(rows);export(rows,hist,v,t)
    for r in rows:print(r['source'],r['case'],[round(r['scored'][k]['primary'],3) for k in SETTINGS[:7]])
