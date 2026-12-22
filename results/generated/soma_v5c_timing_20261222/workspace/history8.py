"""Recompute each prior cohort from its events, using matched original parent as baseline."""
from analysis8 import *
def historic(d):
    raw=[];contrib=[];sensitivity=[];top=[];control=[]
    s_all=set()
    for ix in range(4):
        if ix<3:
            root='history/'+str(ix)+'/'
            for p,h in read(root+'source.json')['files'].items():assert sha(p)==h,p
            e=[r for r in load_csv(root+'events.csv')if r.get('version','v5')=='v5']
            ck=load_csv(root+'checks.csv')
            macro=load_csv(root+'macro.csv') if ix==0 else by(load_csv(root+'groups.csv'),dataset='macro',version='v5')
            prev=(3,12,12)[ix]
        elif len(d['shared'])==12:
            e=by(d['events'],version='v5');ck=d['checks']
            macro=by(d['groups'],dataset='macro',version='v5');prev=12
        else:break
        ids=sorted(set(int(z['seed'])for z in e));assert len(ids)==prev and not set(ids)&s_all
        s_all.update(ids)
        assert len(e)==prev*5*2*4
        base={(t['name'],int(t['stage'])):t for t in e if t['arm']=='plain'}
        def collapse(rows,k,omit=None):
            return mean(mean(float(x[k])for x in rows if x['dataset']==ds and int(x['seed'])!=omit)for ds in datasets)
        per={}
        for a in arms:
            group=by(e,arm=a);x=exact(macro,arm=a)
            assert all(near(collapse(group,k),float(x[k]))for k in ['gap','seen','new','old','end'])
            attempts=[r for r in ck if a in r['methods'].split('+')]
            assert len(attempts)==int(x['N'])
            assert sum(1 for r in group if r['t'] not in ('',None))==int(x['checks_in_window'])
            for r in group:
                y=base[r['name'],int(r['stage'])]
                w=1/(4*prev*len(family_list(r['dataset']))*2)
                r['contribution']=w*(float(r['seen'])-float(y['seen']))
                r['delta_gap']=w*(float(y['gap'])-float(r['gap']))
                if not r['op']:
                    assert abs(r['contribution'])<1e-9 and abs(r['delta_gap'])<1e-9
                elif a=='ema':
                    top.append(dict(cohort=ix,name=r['name'],stage=r['stage'],op=r['op'],step=r['t'],
                        baseline=float(y['seen']),after=float(r['seen']),gain_vs_warm=float(r['gain']),contribution=r['contribution'],gap_help=r['delta_gap']))
            for op in ['grow','split','merge','prune']:
                v=by(group,op=op);pairs=by(attempts,op=op)
                contrib.append(dict(cohort=ix,arm=a,op=op,accepted=len(pairs),inside=len(v),pos=sum(float(k['ba_gain'])>1e-9 for k in pairs),
                    neg=sum(float(k['ba_gain'])< -1e-9 for k in pairs),post_mean=avg(float(k['ba_gain'])for k in pairs),
                    contribution=total(v,'contribution'),gap_help=total(v,'delta_gap')))
            z=by(contrib,cohort=ix,arm=a)
            assert total(z,'accepted')==int(x['accepted'])
            if a!='plain':
                assert near(total(z,'contribution'),collapse(group,'seen')-collapse(by(e,arm='plain'),'seen'))
                assert near(total(z,'gap_help'),collapse(by(e,arm='plain'),'gap')-collapse(group,'gap'))
            raw.append(dict(cohort=ix,n=prev,arm=a,seed_min=ids[0],seed_max=ids[-1],events=len(group),
                requests=len(attempts),hits=int(x['checks_in_window']),accepted=int(x['accepted']),positive=int(x['positive']),
                **{k:float(x[k]) for k in ['gap','seen','ba_gain','end']},delta_parent=total(z,'contribution'),
                **{op:exact(z,op=op)['accepted']for op in ['grow','split','merge','prune']}))
            per[a]=[collapse(group,'seen',omit=i) for i in ids]
        for i,s in enumerate(ids):
            l={a:v[i]for a,v in per.items()}
            sensitivity.append(dict(cohort=ix,omit=s,**l,advantage=l['ema']-max(l['periodic'],l['random'])))
        g=by(raw,cohort=ix)
        for k in ['gap','seen']:
            dif=[]
            for ds in datasets:
                for s in ids:
                    row={a:mean(float(r[k])for r in by(e,dataset=ds,arm=a) if int(r['seed'])==s) for a in methods}
                    dif.append(min(sign(k)*(row['ema']-row[a])for a in methods[1:]))
            val={a:exact(g,arm=a)[k] for a in methods}
            cnt=Counter(map(signed,dif))
            control.append(dict(cohort=ix,metric=k,win=cnt[1],tie=cnt[0],loss=cnt[-1],
                advantage=min(sign(k)*(val['ema']-val[a])for a in methods[1:])))
    top.sort(key=lambda z:(z['cohort'],-z['contribution']))
    ret=dict(cohorts=raw,attribution=contrib,omit=sensitivity,cases_ema=top,leader_history=control)
    for k,v in ret.items():report(k,v)
    return ret
if __name__=='__main__':
    d=historic(dict(shared=[]))
    for q in by(d['cohorts'],arm='ema'):print(q)
    for r in by(d['attribution'],arm='ema'):print(r['cohort'],r['op'],r['accepted'],r['pos'],round(r['contribution'],5),round(r['gap_help'],5))
    print(d['cases_ema'][0]);print(d['leader_history'])
