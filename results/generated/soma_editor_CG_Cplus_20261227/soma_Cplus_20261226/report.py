"""Write the C+ panel from audited outcomes. Only complete seeds enter dataset conclusions."""
from analysis import *
import interpretation
from html import escape
def val(v,n=3):return '—'if v is None else f'{v:.{n}f}'
def pct(v):return val(v)+'%'
def diff(v):return f'{v:+.3f}'
def counts(seq):return ' / '.join(map(str,seq))
def table(head,rows):
    return ('<div class="scroll"><table><thead><tr>'+''.join('<th>'+str(k)+'</th>'for k in head)+'</tr></thead><tbody>'+
            (''.join('<tr>'+''.join('<td>'+str(y)+'</td>'for y in x)+'</tr>' for x in rows)if rows else '<tr><td colspan="'+str(len(head))+'">尚无完整种子</td></tr>')+'</tbody></table></div>')
def laneinfo(name):
    q=load(ROOT/'logs'/(name+'.json'))
    if name=='gpu' and q.get('status')=='waiting':
        helper=load(ROOT/'logs/images.json')
        if helper.get('status') in ('prefix','running','pause','done','failed'):
            q={**q,**helper,'shared':True}
            if q['status'] in ('prefix','running','pause') and time.time()-q['updated']>155:
                q['status']='stale'
    if q.get('status')=='running':
        r=ROOT/'runs'/f"{q['source']}_{q['seed']}"/'attention'/q['case']
        q['progress']=load(r/'progress.json')
    elif q.get('status')=='prefix':
        q['progress']=load(ROOT/'runs'/f"{q['source']}_{q['seed']}"/'attention'/'prefix_progress.json')
    return q

def image_matrix(rows,lane):
    finished={(x['source'],x['seed'],x['case']) for x in rows}
    core=read(ROOT/'training_lock.json')['core']
    matrix=[]
    for src in P['sources'][2:]:
        for s in P['seeds']:
            home=ROOT/'runs'/f'{src}_{s}'/'attention'
            meta=load(home/'prefix600.json')
            active=(lane.get('source'),lane.get('seed'))==(src,s)
            n=load(home/'prefix_progress.json').get('t',0)
            ready=bool(meta and meta.get('core')==core and meta.get('device')=='mps'
                and len(meta.get('rows',[]))==600 and (home/'prefix600.pt').is_file())
            counts={t:(src,s,t) in finished for t in P['main']}
            matrix.append(dict(source=src,seed=s,ready=ready,prefix_step=600 if ready else n,
                active=lane.get('case') if active and lane.get('status') in ('prefix','running') else None,**counts))
    return matrix

def image_box(matrix):
    n=sum(a['ready'] for a in matrix)
    out=[]
    for src in P['sources'][2:]:
        cells=[]
        for a in matrix:
            if a['source']!=src:continue
            k=a['active']
            if a['abrupt'] and a['gradual']:text='两项已核验'
            elif k=='prefix':text=f"共同起点 {a['prefix_step']}/600"
            elif k in CASE and not a[k]:text=CASE[k]+'运行中'
            elif a['abrupt'] or a['gradual']:text='已核验 1/2'
            elif a['ready']:text='起点已保存'
            else:text='排队中'
            cells.append(text)
        out.append([DATA[src],*cells])
    return ('<p><b>图像训练进度</b>　共同起点已保存 '+str(n)+' / 9 份</p>'+
            table(['数据集',*map(str,P['seeds'])],out)+
            '<p class="muted">每个种子的突变与渐变都从同一份第 600 步模型出发。只有跑满 3000 步、完成探针评分并核验通过的条件才计入上方进度。</p>')
def lanes_html(lanes):
    output=[]
    for label,z in lanes.items():
        st=z.get('status','')
        if st=='running':
            p=z['progress'];a=p.get('phase','start')
            phase={'start':'准备中','probe':'任务评分','plain':'完全不编辑','done':'完成'}.get(a,a.replace('Cplus','C+').replace('warm_','只预热 ').replace('_ema',' · EMA-R').replace('_periodic',' · 定期').replace('_random',' · 随机'))
            text=f"{z['source']} · {z['seed']} · {CASE[z['case']]}<br>{phase}　{p.get('t',0)} / {p.get('goal',3000)}"
        elif st=='prefix':
            text=f"{DATA[z['source']]} · {z['seed']}<br>共同起点　{z['progress'].get('t',0)} / 600"
        elif st=='pause':text='等待内存压力降低，已保存的进度保留'
        elif st=='stale':text='等候原队列接续，检查图像进度日志'
        elif st=='waiting':text=f"图像组等待原 C/G 队列<br>原队列正处理第 {z.get('previous','—')} / {z.get('total','—')} 个图像条件"
        else:text={'done':'已完成','failed':'需查日志','incomplete':'有未完成项'}.get(st,'待启动')
        title={'cpu1':'controlled · product_fourier','cpu2':'controlled · mixed_harmonics','gpu':'图像 · Metal GPU'}[label]
        output.append(f'<div><small>{title}</small>{text}</div>')
    return '<div class="lanes">'+''.join(output)+'</div>'
def outcome(d,summary,votes,detail):
    z=summary[d]
    s=[v for v in votes if v['dataset']==d]
    pieces=[f'<section data-d="{d}" class="group"><h2>{DATA[d]} <span>已核验 {z["n"]} / {z["goal"]} 个条件　·　完整种子 {len(s)} / 3</span></h2>']
    if not s:
        pieces.append('<p>等一颗种子的全部条件通过复算后，再比较总体得分。有单项结果时可在下方查看。</p></section>')
        return ''.join(pieces)
    m=z['results']
    pieces.append('<p class="comment">同用 EMA-R，C+ 比 C 的 BA 均值变化 <b>'+diff(m['delta'])+' 点</b>，配对胜 / 平 / 负为 '+counts(z['win']['delta'])+'。在线重构 MSE 相对变化 '+diff(z['mse_pct'])+'%，MSE 越低越好。</p>')
    rows=[]
    for g in RULES:
        v=z['tables'][g]
        rows.append([NAME[g],*[pct(m[g+'_'+t])for t in T],pct(m['warm_'+g+'_ema']),pct(m['plain']),counts(v['first']),v['beats_four']])
    pieces+=[table(['规则','EMA-R','定期','随机','EMA 只预热','完全不编辑','第一次数 · EMA / 定期 / 随机 / 并列','胜四对照'],rows),
      '<p>第一次数按每个种子单独比较三种时机。胜四对照还要求 EMA-R 胜过同日程只预热和完全不编辑。完整票数少，均值差只描述这批样本。</p>']
    pieces.append(table(['种子','C · EMA-R','C+ · EMA-R','变化 / 点','C+ · 定期','C+ · 随机','C+ 时机第一','C → C+ 接受次数','MSE 相对变化'],
            [[a['seed'],pct(a['C_ema']),pct(a['Cplus_ema']),diff(a['delta']),pct(a['Cplus_periodic']),pct(a['Cplus_random']),TIME[a['Cplus_winner']],
             str(a['C_ema_accepted'])+' → '+str(a['Cplus_ema_accepted']),diff(100*a['delta_mse']/a['C_ema_mse'])+'%']for a in s]))
    pieces.append('<p class="comment">'+''.join(interpretation.lines(z,s))+'</p>')
    a=[]
    for g in RULES:
        for t in T:
            v=z['tables'][g]['timing'][t];k=g+'_'+t
            a.append([NAME[g]+' · '+TIME[t],v['n'],v['accepted'],val(v['dim'],2),v['extra'],val(m[k+'_mse'],7),pct(m[k])])
    pieces.append('<details><summary>查看实际申请次数、结构与开销</summary>'+table(['策略','申请','接受','末维均值','逻辑额外更新','在线 MSE','主 BA'],a)+'<p>次数对种子和子条件求和。EMA-R 先运行，定期和随机按其实际申请数匹配，拒绝也计一次。C 与 C+ 的后续轨迹可能不同，次数在每条规则内部匹配。不同策略共享的计算只执行一次。</p></details>')
    levels={}
    for w in detail:
        if w['dataset']==d:levels.setdefault(w['part'],[]).append(w)
    a=[]
    for k,u in levels.items():
        assert len(u)==len(s)
        a.append([escape(k),pct(mean(w['C_ema']for w in u)),pct(mean(w['Cplus_ema']for w in u)),diff(mean(w['delta']for w in u)),
                 counts(wtl([w['delta']for w in u])),pct(mean(w['Cplus_periodic']for w in u)),pct(mean(w['Cplus_random']for w in u))])
    pieces.append('<details><summary>分任务、突变与渐变、末步 BA</summary>'+table(['分项','C · EMA-R','C+ · EMA-R','变化 / 点','C+ 对 C 胜 / 平 / 负','C+ · 定期','C+ · 随机'],a)+'<p>各任务只在已到达的测量点计分。各分项来自同一批模型，不能当作额外种子。</p></details></section>')
    return ''.join(pieces)
def compact(r,hist):
    item=dict(**identity(r),file=r['file'],edges=r['edges'],policies={})
    for k in SETTINGS:
        v=r['policies'][k];sc=r['scored'][k]
        a=[z for z in hist if z['source']==r['source'] and z['seed']==r['seed']and z['case']==r['case'] and z['policy']==k]
        item['policies'][k]=dict(primary=sc['primary'],end=sc['final'],mse=v['raw_mse'],updates=v['extra'],dim=v['final']['dc']+4,
                         calls=v['requests'],outcomes=v['outcomes'],events=a,curve=[dict(t=x['t'],mean=x['mean_ba'],**x['tasks'])for x in sc['samples'][:-1]])
    return item
def note(now,state,rows,summary,votes,historical,warnings):
    s=['# SOMA　C+ 有限容差试验',f"{now}　·　{state}　·　已核验 {len(rows)} / 30 个条件，{len(votes)} / 12 张完整种子票。",
       '主结果以两次切换后各 500 步内的任务平均 BA 为准。比较 C+ 和 C 时固定触发方式，再比较 C+ 内部的三种时机。每个数据集的完整种子单独计票。',*warnings]
    for d,z in summary.items():
        s.extend(['## '+DATA[d],f"条件 {z['n']} / {z['goal']}，完整种子 {z['seeds']} / 3。"])
        if not z['seeds']:continue
        m=z['results']
        t=['|规则|EMA-R|定期|随机|只预热 · EMA|不编辑|时机第一次数（EMA / 定期 / 随机 / 并列）|','|---|---:|---:|---:|---:|---:|---:|']
        for g in RULES:
            t.append('|'+NAME[g]+'|'+'|'.join(pct(m[k])for k in [g+'_'+x for x in T]+['warm_'+g+'_ema','plain'])+'|'+counts(z['tables'][g]['first'])+'|')
        s.append('\n'.join(t))
        s.extend([f"使用 EMA-R 时，C+ 相对 C 的 BA 变化 {diff(m['delta'])} 个百分点，胜 / 平 / 负为 {counts(z['win']['delta'])}。观察窗内在线 MSE 的相对变化为 {diff(z['mse_pct'])}%。",
                 f"C+ 下，EMA-R 对定期、随机的均值差为 {diff(m['vs_periodic'])}、{diff(m['vs_random'])} 个百分点。超过两种时机与两种不编辑对照的种子数为 {z['tables']['Cplus']['beats_four']} / {z['seeds']}。"])
        s.append(''.join(interpretation.lines(z,[x for x in votes if x['dataset']==d])))
    cost=[x for x in read(DIR/'cost_summary.json') if x['policy']=='C_ema'and not x['first']]
    s.append('## 单独改变 P3 的影响')
    s.append(f"在冻结的 {sum(x['n']for x in cost)} 次原 C 的 EMA-R 申请上，固定候选、既有父模型和测量值。P3 置零、减半和加倍时，分别改变了 {sum(x['C_0_changed']for x in cost)}、{sum(x['C_half_changed']for x in cost)}、{sum(x['C_double_changed']for x in cost)} 次验收。这项核查只重新判定门槛，未重训不同 P3 的轨迹。")
    s+=['## 历史首次申请回放','这是开发诊断。对既有首次申请，从同一快照、同样后续样本在 +100 到 +300 步实测五次任务 BA。与只预热相比时，未申请计零结构收益。历史样本用于定位机制，不加入新种子票数。图像候选诊断复用开发探针。']
    for d,z in historical.items():
        s.append(f"- {DATA[d]} 的 {z['n']} 个历史条件中改变了 {z['changed']} 项首次决策，平均 BA 变化 {diff(z['mean_delta'])} 个百分点。新增接受中有 {z['mse_worse']} 项确认时 MSE 上升。")
    s+=['## 限制','C+ 只改变验收，在提名和确认一致时，用基线重构能量与自身损失波动限制额外容差。未触发时不会改变行为。三个新训练种子仍沿用既有数据池，本轮为开发验证，不作显著性或普遍领先声明。']
    write(DIR/'findings.md','\n\n'.join(s)+'\n')
def generate():
    rows,hist,fail=load_all()
    summary,votes,details=summarize(rows);export(rows,hist,votes,details)
    old=read(DIR/'historical.json');assert old['rule_sha']==sha(ROOT/'acceptance.py')
    lanes={name:laneinfo(name)for name in ['cpu1','cpu2','gpu']}
    matrix=image_matrix(rows,lanes['gpu'])
    ctrl=load(ROOT/'logs/supervisor.json')
    warns=['核验未通过　'+str(z)for z in fail]
    for k,o in lanes.items():
        if o.get('status') in ('incomplete','failed'):warns.append(k+' 有未完成的队列，请检查 logs。')
    if len(rows)==30 and not warns:state='本轮已完成'
    elif warns:state='需检查'
    elif time.time()-ctrl.get('updated',0)>100:state='等待后台进度'
    else:state='运行中'
    now=time.strftime('%Y-%m-%d %H:%M:%S')
    h=old['summary']
    note(now,state,rows,summary,votes,h,warns)
    payload=dict(updated=time.time(),state=state,total=30,done=len(rows),votes=len(votes),datasets=summary,lanes=lanes,image_jobs=matrix,alerts=warns)
    dump(DIR/'status.json',payload)
    stats=table(['数据集','已核验条件','完整票','C · EMA-R','C+ · EMA-R','变化 / 点','胜 / 平 / 负','C+ 的 EMA 时机第一'],
        [[DATA[d],str(z['n'])+' / '+str(z['goal']),str(z['seeds'])+' / 3']+([pct(z['results']['C_ema']),pct(z['results']['Cplus_ema']),
        diff(z['results']['delta']),counts(z['win']['delta']),str(z['tables']['Cplus']['first'][0])+' / '+str(z['seeds'])] if z['seeds'] else ['—']*5)
        for d,z in summary.items()])
    history=table(['历史数据','有申请 / 条件','首次接受 C → C+','新增胜 / 负','C 比只预热','C+ 比只预热','变化 / 点','新增中确认 MSE 上升'],
        [[DATA[d],str(v['fired'])+' / '+str(v['n']),str(v['C'])+' → '+str(v['Cplus']),counts([v['w'],v['l']]),diff(v['mean_C']),diff(v['mean_Cplus']),diff(v['mean_delta']),v['mse_worse']]for d,v in h.items()])
    data=dict(records=[compact(r,hist)for r in rows],dataset=DATA,caseNames=CASE,complete=len(rows)==30,at=time.time())
    attrs=dict(example=interpretation.example(hist),cost=interpretation.cost_table(table),now=now,state=state,n=len(rows),votes=len(votes),lanes=lanes_html(lanes)+image_box(matrix),summary=stats,history=history,
        alerts=''.join('<p class="bad">'+escape(z)+'</p>'for z in warns),
        results=''.join(outcome(d,summary,votes,details)for d in DATA),
        data=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/'))
    html=(ROOT/'panel.html').read_text()
    for k,v in attrs.items():html=html.replace('@@'+k+'@@',str(v))
    assert '@@'not in html
    write(ROOT/'index.html',html)
if __name__=='__main__':generate()
