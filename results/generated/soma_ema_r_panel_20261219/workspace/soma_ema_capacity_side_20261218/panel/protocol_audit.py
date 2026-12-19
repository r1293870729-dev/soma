"""Read only the saved logs. Reconcile the fixed, natural-zero and P3 decisions."""
from comparison import COMMON,P3,REC,HERE,TOP,ARMS,DOMAINS,read,obj,sha,group,output,near
from collections import Counter,defaultdict
from statistics import fmean
from math import log,prod
import json,sys

METHODS=['fixed','natural','p3']
TITLES=['固定两次扩维','自然申请·零惩罚','自然申请·非零 P3']
NAMES=['EMA-R','定时','随机']
DS={'controlled':'controlled','dsprites':'dSprites','shapes3d':'Shapes3D','cifar':'CIFAR / CIFAR-C'}
def unit(h,d):
    return (log((d+2)/(d+1))+(3*h+2)*log(2048)/2)/2048

def audit():
    sys.path.insert(0,str(COMMON))
    from audit_selected import check_headers,clock_fixed,clock_natural,sched
    check_headers()
    hp=obj(COMMON/'core/reference/configs/run.json')
    p=obj(P3.parent/'protocol/plan.json')
    selected=obj(P3.parent/'protocol/winner.json')['selected']
    assert (selected['rule'],selected['tier'],selected['lam'])==('up100','one_stage',.00016)
    beta=hp['model']['beta_kl']
    lam=selected['lam']
    assert lam==beta*2048/(1000*hp['batch'])
    assert hp['steps']==3000 and hp['batch']==128 and hp['optimizer']['lr']==.001
    threshold=obj(COMMON/'configs/threshold.json')
    assert threshold['n']==3780 and abs(threshold['H']-6.961766684440559)<1.e-10
    assert set(x['ds'] for x in threshold['calibration'])=={'shapes3d','dsprites'}
    widths={}
    for ds,cfg in hp['datasets'].items():
        if ds=='controlled':widths[ds]=128
        else:widths[ds]=cfg['channels'][-1]*prod(size//(2**len(cfg['channels'])) for size in cfg['shape'][1:])
        assert cfg['likelihood']=='gaussian'
    assert [widths[ds] for ds in DOMAINS]==[128,8192,4096,4096]
    old=read(COMMON/'reports/trajectories.csv'); new=read(P3/'trajectories.csv')
    ce=group(read(COMMON/'reports/events.csv'),'mode split family seed arm')
    pe=group(read(P3/'decisions.csv'),'sample source seed method')
    data={}; points=defaultdict(list); paired=defaultdict(list); totals=Counter();cut_diff=Counter()
    samples=defaultdict(list); tasks=defaultdict(set)
    scorer=sha(COMMON/'assess.py')
    for i,r in enumerate(old+new):
        is_p3='sample' in r
        mode='p3' if is_p3 else r['mode']
        split=r['sample'] if is_p3 else ('dev' if r['split']=='dev' else 'used')
        ds=r['dataset']; seed=r['seed'];src=r['source' if is_p3 else 'family']
        arm=r['method' if is_p3 else 'arm']
        if is_p3:
            assert float(r['lambda_P3'])==lam and r['rule']=='up100'
            ev=pe[split,src,seed,arm]
        else:ev=ce[mode,r['split'],src,seed,arm]
        path=(TOP if is_p3 else COMMON)/r['path']
        logrow=obj(path)
        probe_path=path.with_name('probe_'+path.name)
        probe=obj(probe_path)
        assert logrow['init'] and logrow['order'] and probe['probe_hash']
        assert logrow['model']==r['model' if is_p3 else 'digest']==probe['model']
        assert logrow['width']==probe['dc']==4 and probe['scorer']==scorer
        assert probe['raw_sha']==sha(path)
        if is_p3:assert r['trajectory_sha256']==probe['raw_sha'] and sha(probe_path)==r['probe_sha256']
        assert len(logrow['rows'])==3000 and logrow['ds']==ds and logrow['family']==src and logrow['seed']==int(seed)
        near(fmean(probe['tasks'].values()),r['BA'])
        near(probe['BA'],r['BA'])
        tasks[ds].add(tuple(sorted(probe['tasks'])))
        for task,v in probe['tasks'].items():near(v,r[task])
        n=int(r['N' if is_p3 else 'requests']);k=int(r['accepted'])
        w=int(r['total_width' if is_p3 else 'dim'])
        assert len(logrow['edits'])==len(ev)==n and w==8+k
        assert logrow['steps']==3000+20*n and int(r['extra_updates' if is_p3 else 'all_extra'])==40*n
        when=[int(x['t']) for x in ev]
        if arm=='ema_R':
            alarms=(clock_fixed if mode=='fixed' else clock_natural)(logrow['rows'])
            assert when==[x[0] for x in alarms]
            if mode=='fixed':
                assert sum(x[1] is None for x in alarms)==int(r['deadlines'])
        elif mode=='fixed':
            from policies import target
            assert when==[target(int(seed),j,arm) for j in range(2)]
        else:assert when==sched(n,arm,int(seed),src)
        d=4; h=widths[ds]
        for j,(q,e) in enumerate(zip(logrow['edits'],ev),start=1):
            t=q['t'];assert t==int(e['t'])
            js=[q[z]['J']for z in ['pre','local_null','child']]
            for a,b in zip(js,(['J_before','J_null','J_grow'] if is_p3 else ['Jpre','Jnull','Jgrow'])):near(a,e[b])
            g=min(js[:2])-js[2]
            near(g,q['net_before_penalty']);near(g,e['G' if is_p3 else 'gain'])
            cost=unit(h,d);near(cost,q['unit_cost'])
            charge=lam*cost if is_p3 else 0.
            if is_p3:
                near(cost,e['P3_unit']);near(charge,e['charge']);near(g-charge,e['net'])
                assert d==int(e['dc_before'])
                if 'cut' in q and abs(q['cut']-charge)>1e-10:cut_diff[split]+=1
            take=mode=='fixed' or g>charge
            assert take==bool(q['grow'])==bool(int(e['accepted']))==bool(int(logrow['mask'][j-1]))
            if split=='dev':
                points[mode,arm,src,seed].append(dict(t=t,d=d,h=h,js=js,g=g,fee=charge,net=g-charge,take=take))
            totals[split,mode,'events']+=1
            totals[split,mode,'accepted']+=int(take)
            totals[split,mode,'blocked']+=int(0<g<=charge)
            d+=int(take)
        assert d==4+k
        item=dict(ds=ds,src=src,s=int(seed),mode=mode,arm=arm,ba=float(r['BA']),n=n,k=k,w=w,times=when,
                  init=logrow['init'],order=logrow['order'],probe=probe['probe_hash'],device=logrow['device'],model=logrow['model'])
        paired[split,src,seed].append(item)
        samples[split,ds,mode,arm].append(item)
        totals[split,mode,'traces']+=1
    verify=Counter()
    for (split,src,seed),items in paired.items():
        assert len(items)==(3 if split=='fresh' else 9)
        for field in ['init','order','probe']:
            ok=len(set(x[field] for x in items))==1
            verify[split,field]+=int(ok)
            if not ok:print('Unmatched',split,src,seed,field)
        for m in set(x['mode']for x in items):
            trio=[x for x in items if x['mode']==m]
            assert len(trio)==3 and len(set(x['n']for x in trio))==1
            assert all(len(set(x[k]for x in trio))==1 for k in ['init','order','probe'])
        verify[split,'groups']+=1
    print('Paired identity checks',dict(verify))
    assert all(verify[s,c]==verify[s,'groups'] for s in ['dev','used','fresh'] for c in ['init','order','probe'])
    assert all(len(q)==1 for q in tasks.values())
    print('Protocol events',dict(totals),'archival cut field differences',dict(cut_diff))
    data['ds']=[]
    for ds in DOMAINS:
        h=widths[ds]
        t={'ds':ds,'name':DS[ds],'h':h,'params':3*h+2,'fee':lam*unit(h,4),'tasks':len(next(iter(tasks[ds])))}
        for part in ['dev','used']:
            t[part]={}
            for m in METHODS:
                out=[]
                for a in ARMS:
                    rec=samples[part,ds,m,a]
                    byseed=defaultdict(list)
                    for v in rec:byseed[v['s']].append(v['ba'])
                    assert len(byseed)==(3 if part=='dev' else 12)
                    out.append(dict(ba=fmean(fmean(ls) for ls in byseed.values()),n=sum(z['n']for z in rec),k=sum(z['k']for z in rec),w=fmean(z['w']for z in rec)))
                t[part][m]=out
        data['ds'].append(t)
    data['examples']=[]
    for (m,a,f,s),events in points.items():
        if m!='p3' or a!='ema_R':continue
        data['examples'].append(dict(source=f,seed=s,ds=paired['dev',f,s][0]['ds'],rows=[points[k,a,f,s] for k in METHODS]))
    data['examples'].sort(key=lambda x:(x['source']!='product_fourier' or x['seed']!='9002',DOMAINS.index(x['ds']),x['source'],x['seed']))
    print('Development comparison:',[(r['name'],[round(r['dev'][m][0]['ba'],3) for m in METHODS])for r in data['ds']])
    print('Example', [(v[0]['t'],v[0]['g'],v[0]['take']) for v in data['examples'][0]['rows']])
    assert verify['dev','groups']==15 and verify['used','groups']==60
    assert all(totals['dev',m,'events']==n for m,n in zip(METHODS,[90,81,81]))
    assert sum(totals[s,'p3','events'] for s in ['dev','used','fresh'])==552
    assert sum(cut_diff.values())==360
    assert (totals['dev','p3','blocked'],totals['dev','p3','accepted'])==(6,33)
    assert (totals['dev','natural','accepted'],totals['dev','fixed','accepted'])==(37,90)
    for (sp,src,s),items in paired.items():
        if sp!='dev':continue
        for a in ARMS:
            rows={it['mode']:it for it in items if it['arm']==a}
            assert rows['natural']['times']==rows['p3']['times']
            if a=='ema_R':
                assert (rows['fixed']['times']==rows['p3']['times'])==(src!='cifar')
    states=read(P3/'penalty_effect.csv')
    for x in data['ds']:
        changes=[]
        for i,arm in enumerate(ARMS):
            effect,=[r for r in states if r['sample']=='dev' and r['dataset']==x['ds'] and r['arm']==arm]
            near(effect['before'],x['dev']['natural'][i]['ba']);near(effect['after'],x['dev']['p3'][i]['ba'])
            changed=sum(1 for a in samples['dev',x['ds'],'p3',arm] if
                a['model']!=next(b['model'] for b in samples['dev',x['ds'],'natural',arm] if b['s']==a['s'] and b['src']==a['src']))
            assert changed==int(effect['changed'])
            changes.append(changed)
        x['changes']=changes
    assert [x['changes']for x in data['ds']]==[[2,2,1],[0,0,0],[0,1,0],[0,0,0]]
    assert len(data['examples'])==15 and len(read(P3/'screen.csv'))==24
    assert sum(int(r['state']=='qualified')for r in read(P3/'screen.csv'))==2
    assert all(r[0]['t']==970 and r[0]['js']==data['examples'][0]['rows'][0][0]['js']for r in data['examples'][0]['rows'])
    assert [r[0]['take']for r in data['examples'][0]['rows']]==[True,True,False]
    assert [r[1]['take']for r in data['examples'][0]['rows']]==[True,False,True]
    assert sum(r['dev']['p3'][0]['n']for r in data['ds'])==27
    assert sum(r['dev']['p3'][0]['k']for r in data['ds'])==12
    assert sum(r['dev']['natural'][0]['k']for r in data['ds'])==13
    for part in ['dev','used']:
        for m,code in [('fixed','fixedDev' if part=='dev' else 'fixedCheck'),('p3',part)]:
            for x in data['ds']:
                q,=[v for v in read(HERE/'terminal_comparison.csv')if v['group']==code and v['dataset']==x['ds']]
                for v,a in zip(x[part][m],ARMS):near(v['ba'],q[a])
                assert x[part][m][0]['k']==int(q['ema_accepts'])
    data['oldControlled']=[x for x in data['ds'] if x['ds']=='controlled'][0]['used']['natural'][0]['ba']
    data['oldP3']=[x for x in data['ds'] if x['ds']=='controlled'][0]['used']['p3'][0]['ba']
    for field in ['oldControlled','oldP3']:data[field]=round(data[field],2)
    rows=[]
    for x in data['ds']:
        for m,title in zip(METHODS,TITLES):
            z=x['dev'][m][0]
            rows.append({'数据集':x['name'],'指标':'EMA-R 第 3000 步任务平均 BA','用途':'开发版本核对，参与选参','种子':'9001–9003',
              '协议':title,'EMA-R BA %':z['ba'],'初始共享维':4,'初始私有维':4,'任务数':x['tasks'],'h':x['h'],
              '允许到期兜底':'是' if m=='fixed' else '否','等待步数':100,'标准化阈值':threshold['H'],
              '非零惩罚系数λ':lam if m=='p3' else ('跳过验收'if m=='fixed'else 0),
              '保留条件':['强制保留','G > 0','G > λ × U'][METHODS.index(m)],'首次实际扣分':x['fee'] if m=='p3' else 0,
              'EMA-R 申请数':z['n'],'EMA-R 接受数':z['k'],'平均总末维':z['w'],'新增有效容量估计':x['params'],
              '对照申请次数':'固定两次' if m=='fixed'else '事后逐轨迹匹配 EMA-R 的申请次数'})
        del x['used']
        for m in METHODS:
            x['dev'][m]=x['dev'][m][0]
    output('EMA_R_protocols.csv',rows)
    data['csv']=(HERE/'EMA_R_protocols.csv').read_text(encoding='utf-8-sig')
    return data
if __name__=='__main__':audit()
