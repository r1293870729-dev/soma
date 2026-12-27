"""Local live monitor. Reads sealed results, no feedback to training."""
from paired import *
import findings,strata
from html import escape
import datetime
def fmt(n):return '—' if n is None else f'{n:.3f}%'
def diff(n):return '—' if n is None else f'{n:+.3f}'
def counts(w):return f"{w['W']} / {w['T']} / {w['L']}"
def table(cols,data,empty='待完整配对'):
    h='<div class="scroll"><table><thead><tr>'+''.join('<th>'+z+'</th>'for z in cols)+'</tr></thead><tbody>'
    if not data:h+=f'<tr><td colspan="{len(cols)}">{empty}</td></tr>'
    for row in data:h+='<tr>'+''.join('<td>'+str(v)+'</td>'for v in row)+'</tr>'
    return h+'</tbody></table></div>'
def meter(n,m):
    return f'<progress max="{m}" value="{n}"></progress>'
def status(lane):
    r=load(ROOT/'logs'/(lane+'.json'));now=r.get('status','unknown')
    step=load(ROOT/'logs'/('start_'+lane+'.json'))if now=='prefix'else {}
    if now=='running':
        step=load(ROOT/'runs'/f"{r['source']}_{r['seed']}"/r['arch']/r['case']/'progress.json')
    return dict(**r,progress=step)
def current(lane,data):
    title='CPU · controlled'if lane=='cpu'else 'Metal GPU · 图像'
    r=data[lane];s=r.get('status');p=r['progress']
    a={'prefix':'准备快照','done':'已完成','running':'运行中','failed':'异常中止','incomplete':'部分失败'}.get(s,'待启动')
    detail=''
    if s=='running':
        tag={'probe':'主任务探针','fork_probe':'备选探针','fork':'追踪备选','start':'初始化','done':'已完成'}
        now=p.get('phase','start')
        detail=f"{r['source']} · {r['seed']} · {CASES[r['case']]}<br>{tag.get(now,LABEL.get(now,now))}　{p.get('t',0)} / {p.get('goal',3000)}"
    elif s=='prefix':detail=f"{p.get('source','')} · {p.get('seed','')} · {p.get('target',0)} / 600"
    else:detail=escape(str(r.get('error','')))
    return f'<div class="lane"><b>{title}</b>　<span>{a}</span><div>{detail}</div></div>'
def overview(info):
    lines=[]
    for d,x in info.items():
        for g in ('G','C'):
            q=x['rules'][g];n=x['paired']
            top=[TN[k]for k in T if q[k]>=7]
            state='待满 12 票'if n<12 else top[0]+' 多数'if top else '未形成多数'
            lines.append([DS[d] if g=='G'else '',f'<b>{g}</b>',str(x['done'])+' / '+str(x['goal'])if g=='G'else '',str(n)+' / 12',
                         *[q[k]if n else '—' for k in (*T,'tie','no_request','all_win')],state])
    return table(['数据集','提名','完成条件','完整票','EMA-R 第一','定期第一','随机第一','并列','其中无机会','EMA-R 胜四对照','时机结论'],lines)
def section(d,x,votes,tests,records,metadata,secondary):
    v=[a for a in votes if a['dataset']==d]
    t=[a for a in tests if a['dataset']==d]
    a=[a for a in records if a['dataset']==d]
    h=f'<section class="one" data-d="{d}"><h2>{DS[d]} <small>{len(v)} / 12 个配对种子</small></h2>'
    if not v:h+='<p>等待本数据集第一个完整种子。已完成的单项结果见下方条件明细。</p>'
    else:
        h+=table(['规则','EMA-R','定期','随机','只预热 · EMA','完全不编辑','胜定期 / 平 / 负','胜随机 / 平 / 负'],
             [[g,*[fmt(x['rules'][g]['mean'][k])for k in (g+'_ema',g+'_periodic',g+'_random','warm_'+g+'_ema','plain')],
              *[counts(x['rules'][g]['comparisons'][g+'_'+z])for z in ('periodic','random')]]for g in ('G','C')])
        h+='<p>只用完整种子计算各列均值。下面的差值逐种子配对，BA 越高越好，差值单位为百分点。</p>'
        h+=table(['G · EMA-R 对比','胜 / 平 / 负','中位差','非平局','单侧 p','Holm 校正 p'],
                 [[LABEL[y['reference']],counts(y),diff(y['median_pp']),y['effective'],f"{y['p']:.5f}" if 'p'in y else '待齐',
                   f"{y['p_holm']:.5f}" if 'p_holm'in y else '待齐']for y in t])
        h+='<details><summary>逐种子分数与 C 相对非编辑对照的胜负</summary>'
        h+=table(['种子','规则','EMA-R','定期','随机','时机第一','比强对照','比只预热','比不编辑','EMA 申请'],
             [[z['seed'],g,*[fmt(z[g+'_'+m])for m in T],TN.get(z[g+'_winner'],'并列'),diff(z[g+'_strongest_difference']),
             diff(z[g+'_ema_minus_warm_'+g+'_ema']),diff(z[g+'_ema_minus_plain']),z[g+'_N']] for z in v for g in ('G','C')])
        h+=table(['C · EMA-R 对比','胜 / 平 / 负','中位差'],[[LABEL[k],counts(y),diff(y['median_pp'])]for k,y in x['rules']['C']['comparisons'].items()])+'</details>'
        h+='<details><summary>突变与渐变、前后两次切换、分任务和末步结果</summary><p>以下每行只用本数据集的完整种子。每个探针仅统计已到达且处在主观察窗内的时点。每行的第一次数按该行分数另算，所有分项都来自同一批训练，不额外计入主票。</p>'
        h+=table(['分项','水平 / 任务','规则','EMA-R','定期','随机','只预热 · EMA','完全不编辑','EMA / 定期 / 随机 / 并列'],
            [[z['category'],z['level'],z['gate'],*[fmt(z[t])for t in ('ema','periodic','random','warm','no_edit')],
              ' / '.join(str(z[t])for t in ('ema_first','periodic_first','random_first','tied'))] for z in secondary])+'</details>'
    if a:
        h+='<details><summary>申请与开销 · 含已完成但尚未凑成整票的条件</summary>'
        data=[]
        for k in SETTINGS[1:]:
            b=[r['policies'][k]for r in a]
            data.append([LABEL[k],sum(len(z['requests'])for z in b),sum(z['accepted']for z in b),f"{mean(z['final']['dc']+4 for z in b):.2f}",
                     sum(z['extra']for z in b),sum(z['run']==k for z in b),f"{sum(z['physical_seconds']for z in b if z['run']==k):.1f}"])
        h+=table(['策略','申请 / 预热','接受','末维均值','逻辑追加更新','独有路径数','路径实耗秒'],data)
        h+=f"<p>只预热沿用对应时刻，不申请编辑。相同路径仅在首次计算时计时，缓存复用会影响耗时，不能直接用这列比较算力效率。独立候选追踪另有 {sum(r['forks'].get('updates',0)for r in a):,} 个训练更新。</p></details>"
        h+='<details><summary>第一次 EMA-R 申请的候选漏选诊断</summary>'
        h+='<p class="tint">'+findings.diagnostic_text(findings.diag(a,metadata))+'</p>'
        h+='<p>探索性分解　'+findings.screen_notes.breakdown_text(findings.screen_notes.breakdown(a,metadata))+'</p>'
        y=[];n=0
        for r in a:
            fs=r['forks']['by_arm']
            if not fs:continue
            n+=1
            for rec in metadata[trial_key(r)]['events']:
                if rec['policy']!='G_ema' or rec['request']!=1:continue
                op=rec['op'];z=fs[op];alt=fs.get('alt_'+op)
                y.append((op,rec['G_eligible']==0,z['gain']>EPS,rec['deployed']==op,z['gain']<-EPS,alt is not None,alt is not None and alt['gain']>z['gain']+EPS))
        data=[]
        for op in OP:
            vals=[x for x in y if x[0]==op]
            if vals:data.append([OP[op],len(vals),sum(z[1]for z in vals),sum(z[1]and z[2]for z in vals),sum(z[3]for z in vals),
                        sum(z[3]and z[4]for z in vals),str(sum(z[6]for z in vals))+' / '+str(sum(z[5]for z in vals))])
        h+=f'<p>{n} 个有自然申请的条件。计数单位是候选，不能当作独立种子。漏选仅指候选后续探针高于同预热不编辑，未必通过确认或优于实际部署。</p>'
        h+=table(['操作','合法','G 筛掉','筛掉且高于不编辑','G 采用','采用却低于不编辑','另选位置更好 / 有备选'],data,'尚无自然申请')+'</details>'
    return h+'</section>'
def compact(r,meta):
    m=meta[trial_key(r)]
    a=dict(**identity(r),edges=r['edges'],link=r['link'],unique=r['unique'])
    a['policies']={};a['alarms']=m['alarms']
    for k,z in r['policies'].items():
        u=r['scored'][k]
        a['policies'][k]=dict(request=z['requests'],ops=z['outcomes'],run=z['run'],accepted=z['accepted'],extra=z['extra'],
             dims=[z['final'][j]for j in ['K','E','dc']],primary=u['primary'],changes=u['changes'],end=u['final'],
             curve=[dict(t=w['t'],mean=w['mean_ba'],**w['tasks'])for w in u['samples']])
    a['fork']=dict(**{k:v for k,v in r['forks'].items()if k!='by_arm'},
                  by_arm={k:dict(gain=v['gain'],task=v['task_gain'],ba=v['ba']) for k,v in r['forks']['by_arm'].items()},
                  events=[x for x in m['events']if x['policy']=='G_ema'and x['request']==1],alts=m['alts'])
    return a
def main():
    rows,errors,m,aud=collect()
    info,votes,tests=summarize(rows,errors)
    exports(rows,m,info,votes,tests)
    splits=strata.make(rows,votes)
    lanes={l:status(l)for l in ('cpu','gpu')}
    control=load(ROOT/'logs/supervisor.json')
    notices=[]
    if errors:notices.append('校验异常，已暂停计入以下结果。'+str(errors)[:540])
    for k,l in lanes.items():
        if l.get('previous_errors')or l.get('errors')or l.get('status')in ('incomplete','failed'):
            notices.append(k+' 队列异常，请检查 logs 目录。')
    if len(rows)==120:state='完成'
    elif notices or control.get('status')in ('done','incomplete'):state='需检查'
    elif time.time()-control.get('updated',0)>150:state='等待心跳'
    else:state='运行中'
    now=time.time()
    count=len(rows);prefix=len(list(ROOT.glob('runs/*/*/prefix600.json')))
    report=dict(updated=now,state=state,lanes=lanes,done=count,total=120,prefix=prefix,logical_paths=13*count,unique=sum(x['unique']for x in rows),
                complete_votes=len(votes),datasets=info,tests=tests,errors=errors,notices=notices)
    findings.create(report,rows,m,votes,tests)
    dump(OUT/'status.json',report)
    data=dict(records=[compact(r,m)for r in rows],dataset=DS,labels=LABEL,caseNames=CASES,ops=OP,now=round(now),complete=state=='完成')
    attrs=dict(time=datetime.datetime.now().strftime('%m-%d %H:%M:%S'),state=state,prefix=prefix,done=count,votes=len(votes),logical=13*count,unique=report['unique'],
         notice=''.join('<p class="notice">'+escape(z)+'</p>' for z in notices),lanes=''.join(current(k,lanes)for k in ('cpu','gpu')),
         overview=overview(info),sections=''.join(section(d,info[d],votes,tests,rows,m,splits[d])for d in DS),meter=meter(count,120),
         data=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/'))
    page=(ROOT/'template.html').read_text()
    for k,v in attrs.items():page=page.replace('@@'+k+'@@',str(v))
    assert '@@'not in page
    save(ROOT/'index.html',page)
if __name__=='__main__':main()
