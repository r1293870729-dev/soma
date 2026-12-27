"""Descriptive registered outcomes only, computed after pairing every required cell."""
from paired import *
def stratified(dataset,rows,votes):
    items=[]
    for z in votes:
        if z['dataset']!=dataset:continue
        s=z['seed']
        paired=[r for r in rows if r['dataset']==dataset and r['seed']==s]
        assert len(paired)==2*len(opp(dataset))
        tasks=list(paired[0]['scored']['plain']['samples'][-1]['tasks'])
        def emit(category,level,subset,lookup):
            b={k:mean(lookup(r['scored'][k])for r in subset)for k in SETTINGS}
            items.append(dict(dataset=dataset,seed=s,category=category,level=level,conditions=len(subset),**b))
        for case in P['main']:emit('形态',CASES[case],[r for r in paired if r['case']==case],lambda sc:sc['primary'])
        for j in [0,1]:emit('切换',['第一次','第二次'][j],paired,lambda sc:sc['changes'][j])
        if dataset=='controlled':
            for f in opp(dataset):emit('生成器',f,[r for r in paired if r['source']==f],lambda sc:sc['primary'])
        emit('末步','第 3000 步',paired,lambda sc:sc['final'])
        for task in tasks:
            emit('探针',task,paired,lambda sc:mean(y['tasks'][task]for y in sc['samples'][:-1]if task in y['tasks']))
    return items
def scores(items):
    index={}
    for x in items:index.setdefault((x['category'],x['level']),[]).append(x)
    out=[]
    for (kind,level),vals in index.items():
        for g in ('G','C'):
            avg={k:mean(z[g+'_'+k]for z in vals)for k in T}
            top=[winner(z,g)for z in vals]
            counts=[top.count(t)for t in (*T,'tie')]
            out.append(dict(dataset=vals[0]['dataset'],category=kind,level=level,gate=g,paired=len(vals),
                   **avg,no_edit=mean(z['plain']for z in vals),warm=mean(z['warm_'+g+'_ema'] for z in vals),
                   ema_first=counts[0],periodic_first=counts[1],random_first=counts[2],tied=counts[3]))
    return out
def make(records,votes):
    items=[a for d in DS for a in stratified(d,records,votes)]
    indexed={d:scores([t for t in items if t['dataset']==d])for d in DS}
    csvout('secondary_seed',items)
    csvout('secondary_summary',[a for d in DS for a in indexed[d]])
    return indexed
