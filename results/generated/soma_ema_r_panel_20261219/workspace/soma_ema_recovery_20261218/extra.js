if(runs?.complete&&obj.extra){
 (function(){
 const more=obj.extra
 const pane=document.createElement('details')
 pane.innerHTML='<summary>补充分析 · 每次切换中，具体哪些探针表现更好？</summary><p>在各项任务上拆开计算相同的时间平均。旧任务从第 0 步开始，新阶段任务从第 1 步开始。每行对 12 个配对种子等权。选择缺口只显示有切换前成绩的旧任务。</p><div class="row"><label><span>数据集</span><select id="xd"></select></label><label><span>切换</span><select id="xj"><option value="2">S1 → S2</option><option value="3">S2 → S3</option></select></label><label><span>查看</span><select id="xm"><option value="BA">时间平均 BA ↑</option><option value="gap">平均缺口 ↓</option></select></label></div><div id="probeBreak"></div><p>优势列为相对较强对照均值的有利差，正值表示 EMA-R 占优。种子内严格第一要求在同一个种子内同时胜过两组。这里逐项列出所有探针，不将事后找到的一项优势作为确认性结论。</p>'
 $('levelout').after(pane)
 options('xd',runs.ds.map(d=>[d,names[d]]))
 function showProbe(){
 const field=$('xm').value
 const z=more.probe.filter(x=>x.dataset===$('xd').value&&x.stage===+$('xj').value&&x.measure===field)
 $('probeBreak').innerHTML=table(['哪个探针','角色',...labels,'优势 / 点','种子内严格第一'],z.map(p=>[task(p.task),p.role==='old'?'旧任务':'新阶段',...methods.map(k=>field==='BA'?pct(p[k]):fmt(p[k],3)),point(p.advantage),frac(p.strict,p.N)]))
 }
 $('xd').onchange=$('xm').onchange=$('xj').onchange=showProbe
 showProbe()
 $('newlinks').insertAdjacentHTML('beforeend','<a href="probe_windows.csv">逐探针时间平均</a><a href="paired_outcomes.csv">申请速度与下游表现</a><a href="replay_proofs.csv">180 条重放凭证</a><a href="verified.json">独立复算记录</a>')
 })()
}
