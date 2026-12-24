"""Offline, read-only views. Positive effects mean 50 minus 100 unless explicitly labelled."""
from html import escape
from pathlib import Path
from statistics import fmean
from analysis_wait import DS,CELLS,PLAN,edges,wtl
NAMES=dict(controlled='controlled',dsprites='dSprites',shapes3d='Shapes3D',cifar='CIFAR / CIFAR-C',abrupt='突变',gradual='渐变',product_fourier='controlled · Fourier',mixed_harmonics='controlled · 混合谐波',ema50='EMA-R · 50',ema100='EMA-R · 100',period50='定期 · 配平 50',random50='随机 · 配平 50',period100='定期 · 配平 100',random100='随机 · 配平 100',period_live='定期 · 预设',random_live='随机 · 预设',same='两档申请数相同',different='两档申请数不同',both='两档都入窗',only50='仅 50 入窗',only100='仅 100 入窗',neither='两档均未入窗')
BA=lambda x:f'{x:.3f}%'
def diff(x):
    if abs(x)<1e-8:return '0.000'
    return f'{x:+.3f}'
def color(x):return 'pos' if x>1e-8 else 'neg' if x< -1.e-8 else 'zero'
def badge(x):return f'<b class="{color(x)}">{diff(x)}</b>'
def tab(names,lines):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+str(k)+'</th>'for k in names)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>'for x in row)+'</tr>'for row in lines)+'</tbody></table></div>'
def chart(labels,nums):
    limit=max([.05]+list(map(abs,nums)))*1.06
    lines=[]
    for label,q in zip(labels,nums):
        w=abs(q)/limit*50
        lines.append(f'<div class="bar"><span>{label}</span><div class="base"><i class="{color(q)}" style="left:{50 if q>=0 else 50-w:.4f}%;width:{w:.4f}%"></i></div>{badge(q)}</div>')
    return '<div class="chart"><div class="scale">← 等 100 步更高　　　 0 　　　等 50 步更高 →</div>'+''.join(lines)+'</div>'
STYLE="""
:root{--fg:#102d3f;--muted:#455e6c;--accent:#007768;--rust:#ac4317;--line:#dbe5e8}*{box-sizing:border-box}body{margin:0;background:#f1f5f6;color:var(--fg);font:15px/1.65 system-ui,-apple-system,'PingFang SC',sans-serif;font-variant-numeric:tabular-nums}main{max-width:1140px;padding:28px 22px 60px;margin:auto}header{background:#0c3143;color:white;padding:30px;border-radius:20px}h1{font-size:clamp(25px,3vw,37px);line-height:1.3;letter-spacing:-.5px;margin:10px 0}h2{font-size:21px;margin:0 0 6px}h3{font-size:16px;margin:22px 0 6px}p{margin:7px 0 14px;color:var(--muted)}header p{color:#cbe2e9;margin:0}.top{display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px;color:#9de1d1;font-size:13px;font-weight:600}section,.tiles>div{background:white;border:1px solid var(--line);padding:22px;border-radius:16px;margin-top:16px}.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.tiles>div{padding:18px}.tiles span{font-size:13px;color:var(--muted)}.tiles strong{display:block;font-size:27px}.track{height:5px;background:#e4eeee;margin-top:10px;border-radius:5px;overflow:hidden}.track div{background:var(--accent);height:5px}.pos,a{color:var(--accent)}.neg{color:var(--rust)}.zero{color:var(--muted)}a{text-underline-offset:4px}nav{display:flex;flex-wrap:wrap;gap:8px 22px;margin:18px 0 6px;font-weight:600}.scroll{overflow-x:auto}table{border-collapse:collapse;font-size:14px;width:100%;text-align:right;white-space:nowrap}td,th{padding:10px 11px;border-bottom:1px solid var(--line)}th{background:#eff5f6;color:var(--muted);font-weight:550}td:first-child,th:first-child{text-align:left}tr:hover{background:#f6f9f9}.note{padding:14px 18px;background:#eef7f5;border-radius:8px;margin:12px 0;color:#164c49}.warning{color:#973b14;background:#fff1df}.chart{margin:18px 0;border-top:1px solid var(--line);padding-top:12px}.bar,.scale{display:grid;grid-template-columns:195px 1fr 77px;align-items:center;gap:12px;font-size:14px}.bar b{text-align:right}.base{position:relative;background:#f1f5f6;height:20px}.base i{height:70%;display:block;position:absolute;top:15%;background:currentColor}.base:after{position:absolute;left:50%;top:-4px;bottom:-4px;background:#8195a4;width:1px;content:''}.bar{padding:4px 0}.scale{display:block;margin:0 89px 8px 207px;text-align:center;color:var(--muted);font-size:12px}.large{font-size:28px;font-weight:bold}details{margin:12px 0}summary{cursor:pointer;color:var(--accent);font-weight:600}.small,footer{font-size:13px;color:var(--muted)}footer{margin-top:14px}code{white-space:normal;overflow-wrap:anywhere}#stale{display:none} @media(max-width:720px){.tiles{grid-template-columns:1fr 1fr;gap:7px}.tiles>div{padding:12px}main{padding:12px}section,header{padding:15px}.bar{grid-template-columns:103px 1fr 60px;font-size:12px;gap:6px}.scale{margin:0;font-size:11px}h2{font-size:19px}}@media print{body{background:#fff}section{break-inside:avoid}nav{display:none}.scroll{overflow:visible}th,td{padding:5px}}
"""
def render(v,d):
    n=d['n'];end=v['complete'];state=v['state'];dt=v['time']
    title='报警后等 50 步，还是等 100 步？'
    html=[f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>EMA-R · 等待时间独立复核</title><style>{STYLE}</style><body><main><header><div class="top"><span>SOMA　/　EMA-R　 /　独立种子复核</span><span>{state}　 ·　{dt}</span></div><h1>{title}</h1><p>4 个数据集　·　突变及 200 步渐变　·　12 个配对种子　·　每条流 3,000 步　·　编辑操作仅 Grow</p></header>']
    if v['failed']:html.append('<div class="note warning">发现异常，详见 logs 目录。'+escape('、'.join(v['failed']))+'</div>')
    if not end:html.append('<div class="note warning" id="stale">报告已超过 5 分钟未刷新。请检查运行日志及电脑是否休眠。</div>')
    html.append('<nav><a href="#primary">跨数据集结果</a><a href="#cells">分数据集表现</a><a href="#cost">申请与计算</a><a href="#progress">运行队列</a><a href="#method">评价方法</a></nav>')
    html.append('<div class="tiles">'+''.join(f'<div><span>{k}</span><strong>{i} / {total}</strong><div class="track"><div style="width:{i/total*100:.3f}%"></div></div></div>'for k,i,total in zip(['父轨迹组','编辑重放组','已评分组','完整配对种子'],[v['ready'],v['trained'],v['scored'],n],[60,60,60,12]))+'</div>')
    html.append('<section id="primary"><h2>跨数据集的平均任务表现</h2><p>每个完整种子覆盖 8 个条件。差值以平衡准确率 BA 的百分点表示，正值表示等待 50 步更高。</p>')
    if n:
        m=d['mean'];y=d['interval']
        html.append('<div class="note"><div class="large">'+badge(m['delta'])+' 点</div>'+f'50 步 {BA(m["ema50"])}　·　100 步 {BA(m["ema100"])}　·　不编辑 {BA(m["plain"])}<br>完整种子胜 / 平 / 负　'+' / '.join(map(str,d['wtl']))+'　·　差值中位数 '+diff(d['median'])+' 点</div>')
        if y:html.append(f'<p>整种子重抽样 95% 区间 [{y["low"]:+.3f}, {y["high"]:+.3f}] 点。双侧符号翻转检验 p = {y["p"]:.4f}。{v["verdict"]}</p>')
        else:html.append('<p>以上为阶段结果。12 个种子全部配齐后再计算区间和检验。</p>')
        if 'extra' in d:
            ext=d['extra'];a=ext['scope']['all'];im=ext['scope']['images']
            html.append('<h3>三个触发方式在相同申请次数下的表现</h3><p>每个种子内先平均该范围的突变和渐变。最后一列统计 50 步同时高于对应定期和随机的种子数。100 步单独配平，详见下方申请次数。</p>')
            html.append(tab(['范围','EMA-R · 50','配平定期','配平随机','EMA-R · 100','50 − 100 / 点','50 胜两对照'],[(label,BA(r['ema50']),BA(r['period50']),BA(r['random50']),BA(r['ema100']),badge(r['delta']),str(r['beats_both'])+' / 12')for key,label in [('all','四数据集平均')]+[(k,NAMES[k])for k in DS]+[('images','仅三个图像集')]for r in [ext['scope'][key]]]))
            html.append(f'<p class="note">跨数据集平均后，50 步有 {a["beats_both"]}/12 个种子同时超过配平定期和随机。只看三个图像集，50 步比 100 步高 {diff(im["delta"])} 点，{im["wins"]} 胜 {im["ties"]} 平 {im["losses"]} 负。图像子组为事后检查，95% 重抽样区间 [{ext["img"]["low"]:+.3f}, {ext["img"]["high"]:+.3f}] 跨过零。</p>')
            html.append('<h3>每个完整种子的 50 步与 100 步之差</h3>')
        html.append(chart([str(x['seed'])for x in d['detail']],[x['delta'] for x in d['detail']]))
        html.append('<h3>不同观察长度的累计效果</h3>'+tab(['切换后','50 步 − 不编辑','100 步 − 不编辑','50 步 − 100 步'],[(str(u['through'])+' 步',diff(u['vs_plain50']),diff(u['vs_plain100']),badge(u['delta']))for u in d['curves']]))
        html.append('<h3>两种等待分别与各自对照比较</h3>'+tab(['EMA-R','较不编辑','较同预热原结构','较配平定期','较配平随机','较预设定期','较预设随机'],[(w+' 步',*[badge(m[k])for k in ('vs_plain'+w,'vs_warm'+w,'gap'+w+'_period'+w,'gap'+w+'_random'+w,'gap'+w+'_period_live','gap'+w+'_random_live')])for w in ('50','100')]))
    else:html.append('<div class="note">等待首个完整种子。先完成的数据集会在下表中单独显示，不提前汇入跨数据集结果。</div>')
    html.append('</section><section id="cells"><h2>各数据集的配对结果</h2><p>各行使用本条件下已经配齐的种子。controlled 先对两个生成器取平均。胜、平、负均比较同一种子的两种等待。</p>')
    by={(x['dataset'],x['case']):x for x in d['cells']}
    def cell(d0,c):
        label=NAMES[d0]+' · '+NAMES[c]
        r=by.get((d0,c))
        if not r:return [label,'0 / 12']+['—']*5
        return [label,str(r['n'])+' / 12',BA(r['plain']),BA(r['ema50']),BA(r['ema100']),badge(r['delta']),' / '.join(str(r[k]) for k in ('wins','ties','losses'))]
    html.append(tab(['数据集与变化','种子','不编辑','50 步','100 步','差值 / 点','胜 / 平 / 负'],[cell(*x) for x in CELLS]))
    if end and 'extra' in d and d['extra']['cifar_no_requests']:
        html.append(f'<p class="small">CIFAR 渐变的 {ext["cifar_windows"]} 个切换窗口共 {ext["cifar_hits"]} 次命中。两组均未申请编辑，按次数配平的对照同样不编辑，无法据此区分等待时间。</p>')
    if by:
        html.append('<details id="match"><summary>查看分别按申请次数匹配的定期和随机结果</summary>'+tab(['数据集与变化','等待','EMA-R','定期','随机','对定期 / 点','对随机 / 点'],[(NAMES[x]+' · '+NAMES[y],w,BA(q['ema'+w]),BA(q['period'+w]),BA(q['random'+w]),badge(q['gap'+w+'_period'+w]),badge(q['gap'+w+'_random'+w]))for (x,y),q in by.items()for w in ('50','100')])+'</details>')
        html.append('<details id="scores"><summary>查看每个种子及实际切换步数</summary>'+tab(['数据集与变化','种子','两次切换','50 步','100 步','差值 / 点','不编辑'],[(NAMES[x['dataset']]+' · '+NAMES[x['case']],x['seed'],' / '.join(map(str,edges(x['seed']))),BA(x['ema50']),BA(x['ema100']),badge(x['delta']),BA(x['plain']))for x in d['byseed']])+'</details>')
    html.append('</section><section id="cost"><h2>申请次数、验收和实际生效</h2>')
    if n:
        html.append(f'<p>统计 {n} 个完整种子的 {20*n} 个切换窗口。申请、通过计入窗外时刻。窗口生效仅计窗内首次申请且在窗口结束前获批的情况。</p>')
        html.append(tab(['时机规则','申请','通过','入窗','窗内生效','预热更新','分支全部更新','重放秒数'],[(NAMES[r['clock']],r['N'],r['approved'],r['in_window'],r['deployed'],r['warm_steps'],r['branch_updates'],round(r['seconds'])) for r in d['counts']]))
        html.append('<p class="small">每次申请为 Grow 和原结构各预热 20 步。分支更新含预热和评估跟踪。多种规则共用快照，分组数字不能相加。预设日历没有配平申请次数。</p>')
        if 'extra' in d:
            html.append(f'<p>两档都申请的 {ext["both"]} 个窗口中，50 步组有 {ext["lag_wtl"][0]} 次更早申请，{ext["lag_wtl"][1]} 次同时申请，{ext["lag_wtl"][2]} 次更晚。申请时刻之差的中位数为 {ext["lag_median"]:.0f} 步，两档都在窗内生效的有 {ext["both_accepted"]} 个窗口。</p>')
        html.append('<h3>50 步与 100 步的差异来自哪些窗口</h3>'+tab(['分组','窗口数','权重','对总体差值的贡献 / 点'],[(NAMES[x['category']],x['windows'],f"{x['weight']:.1%}",badge(x['contribution'])) for x in d['breakdown']]))
        html.append('<p class="small">前两行和后四行各自分解同一个总体差值。申请数相同也可能出现不同的验收结果，分解不代表纯等待时间的因果效应。</p>')
    else:html.append('<p>等首个跨数据集种子配齐后汇总。申请被拒仍然计次，无报警保留为零。</p>')
    html.append('</section><section id="progress"><h2>本机运行队列</h2><p>每组包含突变和渐变两条轨迹。两条轨迹在第一次切换前共享训练，切换时刻由单独的随机种子生成。</p>')
    html.append(tab(['数据来源','设备','父轨迹','编辑重放','任务评分'],[(NAMES[q['f']],q['device'],*[str(q[k])+' / 12' for k in ('ready','trained','scored')])for q in v['groups']]))
    if v['active']:html.append('<h3>正在处理</h3>'+tab(['阶段','来源','模型种子','当前进度'],v['active']))
    html.append('<details id="calendar"><summary>查看 12 组独立种子和切换时刻</summary>'+tab(['训练种子','时钟种子','切换一','切换二'],[(s,PLAN['timing_seed'][str(s)],*edges(s))for s in PLAN['seeds']])+'</details></section>')
    html.append('''<section id="method"><h2>评价方法与结论边界</h2>
<p><b>等待规则</b>　两组共用不读取阶段标签的 EMA-R 报警。报警后分别至少等 50 或 100 步，此后最多再等 100 步寻找连续两次满足梯度条件的时点。每个半程最多申请一次，没有到期强制申请。</p>
<p><b>编辑验收</b>　初始共享 4 维、私有 4 维，2 个节点。Grow 增加一维共享表示。在申请后 100 步验收，表征改善须超过一个标准误，拟合收益减去 P3 罚分后至少为负一个标准误。罚分为 0.00016 × ΔL / 2048。探针标签不参与决策。</p>
<p><b>主终点</b>　切换后 500 步内，在第 1 步及每 50 步平均当时所有已出现任务的平衡准确率，再平均时点、切换、生成器、变化方式和数据集。主比较为同一完整种子 50 步减 100 步。正值表示更高。先配对、再跨种子平均。逐种子区间使用 20,000 次整种子重抽样，双侧符号翻转检验假设零假设下配对差对称。</p>
<p><b>边界</b>　两个切换各自从未编辑轨迹分叉，窗外申请不带入。每条轨迹按各自的总申请数事后匹配对照，等待时间可能改变次数与验收结果。本轮复核固定数据池内的训练和时机随机性，不使用最终测试集。</p></section>''')
    if 'extra' in d:
        html.append(f'<section><h2>数值与工作量核验</h2><p>NumPy 岭回归产生矩阵运算警告。独立 QR 求解共核对 {ext["qr_count"]:,} 次，最大绝对误差 {ext["qr_max"]:.3g}，最靠近表征验收门槛的余量绝对值为 {ext["min_margin"]:.3g}。核对覆盖全部申请快照。</p><p>父模型实际更新 {ext["base_updates"]:,} 次，去重后的 {ext["snapshots"]:,} 个快照共重放更新 {ext["branch_updates"]:,} 次。预热与跟踪计入重放，复用快照只计一次。</p></section>')
    links=[('STATUS.md','运行与结论'),('scope_summary.csv','范围对照'),('scope_by_seed.csv','逐种子对照'),('../plan.json','冻结方案'),('paired_by_seed.csv','逐种子'),('primary_by_seed.csv','主比较'),('events.csv','逐窗口'),('assignments.csv','申请与验收'),('per_task.csv','逐任务'),('audit.txt','一致性检查')]
    html.append('<nav>'+''.join('<a href="'+f+'">'+label+'</a>'for f,label in links if f in v['links'])+'</nav><footer>本地报告 · '+dt+' · '+('复核结束'if end else '运行期间约每分钟自动刷新')+'</footer></main>')
    if not end:html.append('''<script>
const name="soma-wait50-state";try{const ids=JSON.parse(sessionStorage.getItem(name)||"[]");ids.forEach(k=>{const e=document.getElementById(k);if(e)e.open=true})}catch(e){}
setInterval(()=>{if(Date.now()/1000-'''+str(v['stamp'])+'''>300)document.getElementById('stale').style.display='block'},5000);
setTimeout(()=>{try{sessionStorage.setItem(name,JSON.stringify([...document.querySelectorAll("details[open]")].map(e=>e.id)))}catch(e){} location.reload()},65000);
</script>''')
    html.append('</body></html>')
    return ''.join(html)
