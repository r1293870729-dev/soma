const audit=D.audit;
const ms=['fixed','natural','p3'];
const policyNames=['固定两次','自然 · 零惩罚','自然 · P3'];
const studyTable=(cols,rr,style='')=>`<div class="study-table ${style}"><table><thead><tr>${cols.map(c=>`<th scope="col">${c}</th>`).join('')}</tr></thead><tbody>${rr.map(c=>`<tr><th scope="row">${c[0]}</th>${c.slice(1).map(v=>`<td>${v}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
const compareRows = audit.ds.map(d=>[d.name,...ms.map(k=>{
 const v=d.dev[k];
 return `<strong>${pct(v.ba)}</strong><small>接受 ${v.k} / ${v.n}</small>`;
})]);
get('protocolRows').innerHTML=studyTable(['数据集',...policyNames],compareRows,'versions');
function indicateRule(which) {
 const col=which==='dev'?3:1;
 get('protocolRows').querySelectorAll('tr').forEach(row=>[...row.children].forEach((cell,i)=>cell.classList.toggle('focus',i===col)));
}
indicateRule('dev');
document.querySelectorAll('button[data-arm]').forEach(el=>el.addEventListener('click',()=>indicateRule(el.dataset.arm)));
get('protocolInsight').innerHTML=`<b>以 controlled 为例，三版 EMA-R 的 12 次申请都在相同步数。</b>固定组全部保留，零惩罚组保留 2 次，P3 组保留 1 次。旧 12 个种子的 ${pct(audit.oldControlled)} 对应零惩罚，${pct(audit.oldP3)} 对应非零 P3。上表全用开发种子，每组 3 个。`;
get('chargeRows').innerHTML=studyTable(['数据集','宽度 h','有效增量 3h + 2','首次罚分 C'],audit.ds.map(d=>[d.name,d.h.toLocaleString('en-US'),d.params.toLocaleString('en-US'),fmt(d.fee,8)]),'fees');
const pick=get('tracePick');
const sourceNames={product_fourier:'controlled · 乘积傅里叶',mixed_harmonics:'controlled · 混合谐波',dsprites:'dSprites',cifar:'CIFAR / CIFAR-C',shapes3d:'Shapes3D'};
pick.innerHTML=audit.examples.map((item,i)=>`<option value="${i}">${sourceNames[item.source]}　·　${item.seed}</option>`).join('');
function traceView(slot=0) {
 const ii=Number(pick.value), trace=audit.examples[ii],e=trace.rows[2][slot];
 get('gateStep').innerHTML=trace.rows[2].map((v,i)=>`<button type="button" aria-pressed="${i===slot}" data-slot="${i}">第 ${v.t} 步 · ${v.take?'接受':'拒绝'}</button>`).join('');
 const widthCost=Math.log((e.d+2)/(e.d+1)),paramCount=3*e.h+2;
 const capacityCost=paramCount*Math.log(2048)/2,unit=(widthCost+capacityCost)/2048;
 const proof=`<div class="gate-steps"><div><small>① 维度成本</small><b>ln(${e.d+2} / ${e.d+1}) ≈ ${fmt(widthCost,6)}</b></div><div><small>② 有效参数成本</small><b>${paramCount} × ln(2048) / 2 ≈ ${fmt(capacityCost,4)}</b></div><div><small>③ 实际罚分 C</small><b>0.00016 × ${fmt(unit,8)} ≈ ${fmt(e.fee,8)}</b></div></div>`;
 const namesJ=['编辑前','原结构预热后','扩维预热后'];
 const units=fmt(e.fee,8);
 const jrow=`<div class="case-nums">${e.js.map((n,i)=>`<div><small>${namesJ[i]} J</small><b>${fmt(n,8)}</b></div>`).join('')}</div>`;
 const result=e.take?'接受扩维':'保留原结构';
 const hint=(e.g>0&&!e.take)?'拟合有所改善，但不足以支付新增维度的成本。':e.take?'扩维收益高于 P3 成本，保留新维度。':'拟合收益没有超过零，尚未满足扩维条件。';
 const rows=trace.rows.map((arr,i)=>[policyNames[i],...Array.from({length:2},(_,j)=>{
   const v=arr[j];
   return v?`<span class="${v.take?'keep':''}">${v.t} 步 · ${v.take?'接受':'拒绝'}</span><small>G = ${fmt(v.g,8)}</small>`:'无申请';
 })]);
 const mapped=studyTable(['规则','第一次申请','第二次申请'],rows,'decisions');
 const explain=ii===0?'三版在第 970 步的三项损失完全相同。零惩罚版先扩维、后来拒绝，P3 版恰好相反。两版最终都是 9 维，使用第 9 维的起始时间不同。':trace.ds==='cifar'?'固定组第一次由截止时间兜底。两种自然申请规则各申请一次，比较时请注意实际步数。':'三版在同一时刻首次申请，是否保留由各自的验收规则决定。';
 get('caseInfo').innerHTML=`<p>非零 P3 第 ${slot+1} 次申请 · 第 <b>${e.t}</b> 步。共享维度 d = ${e.d}，网络宽度 h = ${e.h}，增加一维需要 ${paramCount} 个有效参数。</p>${proof}<p class="foot">把 ① 和 ② 相加后除以 2048，得到单位成本 U。用 λ 乘以 U 得到 ③。下方的三项损失用来算收益 G。</p>${jrow}<div class="box">收益 G = <b>${fmt(e.g,8)}</b>，罚分 C = <b>${units}</b>。净收益为 <b>${fmt(e.net,8)}</b>，${result}。${hint}</div>${mapped}<p>${explain}</p>`;
}
pick.addEventListener('change',()=>traceView());
get('gateStep').addEventListener('click',ev=>{
 const b=ev.target.closest('button[data-slot]');
 if(!b)return;
 traceView(Number(b.dataset.slot));
 get('gateStep').querySelector('[aria-pressed="true"]').focus({preventScroll:true});
});
traceView();
get('rulesExport').addEventListener('click',()=>exportCSV('EMA_R_protocols.csv',audit.csv));

