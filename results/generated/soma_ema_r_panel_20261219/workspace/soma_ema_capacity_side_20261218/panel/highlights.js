(() => {
'use strict';
const get = id => document.getElementById(id);
const D = JSON.parse(get('payload').textContent);
const names = ['EMA-R','定时','随机'];
const fmt = (x,n=2) => Number(x).toFixed(n);
const pct = x => fmt(x)+'%';
const bar = x => `<span class="bar" aria-hidden="true"><i style="width:${Math.max(0,Math.min(100,x))}%"></i></span>`;
const hdr = cols => `<div class="row head" role="row">${cols.map(s=>`<span role="columnheader">${s}</span>`).join('')}</div>`;
const score = (v,i) => `<span role="cell" data-name="${names[i]}" aria-label="${names[i]} ${v.replace(/<[^>]*>/g,' ')}" class="${i===0?'score':''}">${v}</span>`;
function table(rows, gap=false) {
 const scale = Math.max(...rows.map(r=>r.margin));
 const heading = hdr(['数据集',...names,gap?'少掉分 / 点':'领先较强对照 / 点']);
 return `<div class="gridtable" role="table" aria-label="${gap?'平均缺口，单位为百分点，越小越好':'平衡准确率，越高越好'}">${heading}${rows.map(r=>`<div class="row" role="row"><span role="rowheader">${r.title}</span>${r.z.map((v,i)=>score(gap?fmt(v,3):pct(v),i)).join('')}<span role="cell" class="adv">${bar(100*r.margin/scale)}<span>${gap?'少 ':'+'}${fmt(r.margin,3)}</span></span></div>`).join('')}</div>`;
}
function bind(key, initial, render) {
 const buttons = [...document.querySelectorAll(`button[data-${key}]`)];
 function update(which) {
   buttons.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset[key]===which)));
   render(which);
 }
 buttons.forEach(b=>b.addEventListener('click',()=>update(b.dataset[key])));
 update(initial);
}
function showGate(which){
 const paid=which==='dev', example=D.audit.examples.find(x=>x.source==='product_fourier'&&x.seed==='9002');
 const first=example.rows[paid?2:0][0],second=example.rows[paid?2:0][1];
 const rule=paid?'非零 P3　λ = 0.00016　·　δ = 0':'固定两次扩维　·　跳过验收，实际罚分为 0';
 const equation=paid?'C = (0.00016 / 2048) × [ln((d + 2) / (d + 1)) + (3h + 2) × ln(2048) / 2]':'每个窗口固定增加 1 维，潜变量总维数 8 → 9 → 10';
 const reason=paid?'只有拟合收益 G 严格大于罚分 C 才扩维。新增一维要增加编码器和解码器的参数，所以要求它带来足够的改善。d 为当前共享维数，h 为网络投影宽度。':'让三种触发方式最终都达到 10 维，便于比较扩维时机。即使 G 为负也会保留新维度。自然申请的零惩罚版仍要求 G > 0。';
 const sample=paid?`第 ${first.t} 步的 G 为 ${fmt(first.g,8)}，低于罚分 ${fmt(first.fee,8)}，<b>拒绝</b>。第 ${second.t} 步的 G 达到 ${fmt(second.g,8)}，超过相同罚分，<b>接受</b>。`:`第 ${first.t} 步和第 ${second.t} 步均<b>保留</b>新维度。第二次 G 为 ${fmt(second.g,8)}，也按计划扩维。`;
 get('gateSummary').innerHTML=`<div class="gate-info">
 <div class="flex"><h3>惩罚设置　${rule}</h3><small>EMA-R、定时和随机共用</small></div>
 <div class="eq">${equation}</div><p>${reason}</p>
 <div class="gate-note"><b>controlled · 乘积傅里叶 · 种子 9002</b>　${sample}</div>
 <a href="#penalty">查看四个数据集的成本与设置依据 ↓</a></div>`;
}
bind('arm','dev',which=>{
 showGate(which);
 const rows=D[which], best=rows.reduce((a,b)=>a.margin>b.margin?a:b);
 const note = which==='dev'
   ? '确认信号后等待 100 步再申请扩维，无到期兜底。P3 惩罚系数为 0.00016，验收通过才保留新维度。定时和随机各自匹配 EMA-R 的申请数。'
   : '每个窗口保留一次扩维，从 8 维增至 10 维。跳过验收，实际扣分为 0。CIFAR 三个种子的首次申请均在第 1650 步到期才执行，因此这里评估了带兜底的规则。';
 get('term').innerHTML = `<p>${note}</p>${table(rows)}<div class="box"><b>${best.title} 领先幅度最大。</b> EMA-R 的末步 BA 为 ${pct(best.z[0])}，比更强的对照高 <b>${fmt(best.margin,3)} 个百分点</b>。四项领先指数据集均值，逐个种子比较有 ${rows.reduce((s,r)=>s+r.k,0)} / 12 组同时领先。</div><p class="foot">BA 越高越好。绿色横条的长度按本表最大领先幅度缩放，差值单位为百分点。</p>`;
});
document.querySelector('.legend').innerHTML=names.map((n,i)=>`<span><i class="dot c${i}"></i>${n}</span>`).join('');
get('timing').innerHTML=D.coverage.map(r=>`<div class="chart"><div class="flex"><h3>${r.title}</h3><span>${r.k} / ${r.n} 个种子领先</span></div>${r.z.map((v,i)=>`<div class="band c${i}"><span>${names[i]}</span>${bar(v)}<b>${pct(v)}</b></div>`).join('')}</div>`).join('');
const coverage=names.map((_,i)=>D.coverage.reduce((s,r)=>s+r.z[i],0)/D.coverage.length);
get('covered').innerHTML=`四数据集等权平均，EMA-R 覆盖切换后前 200 步中的 <b>${pct(coverage[0])}</b>，定时覆盖 ${pct(coverage[1])}，随机覆盖 ${pct(coverage[2])}。这相当于 EMA-R 平均开启约 ${Math.round(2*coverage[0])} 步。覆盖率反映时机是否靠近切换，任务表现需另测。`;
get('temp').innerHTML=table(D.temp);
get('gapTable').innerHTML=table(D.gap,true);
get('arrivalNote').textContent=`在 ${D.arrivalsTotal} 项新阶段任务中，以下 ${D.arrivals.length} 项在切换后 500 步内的平均 BA 同时高于两个对照。每项使用相同的 12 个旧种子，结果用于探索。`;
get('arrivals').innerHTML=table(D.arrivals);
bind('rate','rates',which=>{
 const row=D[which][0];
 const caption=which==='rates'
   ? '四个数据集共记录 120 次切换，每种方式都从这 120 次开始统计。EMA-R 有 18 次持续下降，其中 9 次在 500 步内恢复。三种方式遇到的下降事件不完全相同。'
   : '只比较同一数据来源、种子和阶段，且三种方式都确认下降的 13 次切换。EMA-R 恢复 6 次，比定时多 2 次，比随机多 1 次。这个子集由事后观察确定，样本较少。';
 get('recovery').innerHTML=`<div class="fractions">${row.z.map((v,i)=>`<div class="fraction c${i}"><span class="tagline"><i class="dot c${i}"></i>${names[i]}</span><strong class="big">${pct(v)}</strong><small>${row.num[i]} / ${row.den[i]} 次恢复</small>${bar(v)}</div>`).join('')}</div><div class="box">${caption}</div>`;
});
get('rateRows').innerHTML=`<div class="gridtable rates" role="table" aria-label="各组确认下降后的任务恢复率">${hdr(['数据集',...names])}${D.rates.slice(1).sort((a,b)=>b.z[0]-a.z[0]).map(r=>`<div class="row" role="row"><span role="rowheader">${r.title}</span>${r.z.map((v,i)=>score(`${pct(v)}<small>（${r.num[i]} / ${r.den[i]}）</small>`,i)).join('')}</div>`).join('')}</div>`;
function exportCSV(name,csv){
 const link=document.createElement('a');
 const url=URL.createObjectURL(new Blob(['\ufeff',csv],{type:'text/csv;charset=utf-8'}));
 link.href=url;link.download=name;document.body.appendChild(link);
 link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),2000);
}
get('download').addEventListener('click',()=>exportCSV('EMA_R_highlights.csv',D.csv));
// INSERT-RULES
})();
