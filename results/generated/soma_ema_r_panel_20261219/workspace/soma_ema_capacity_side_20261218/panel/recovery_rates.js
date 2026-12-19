// All recovery denominators refer to complete matched source-seed transitions.
const rateDomains=['all',...domainOrder],titleDS=d=>d==='all'?'四数据集合计':datasets[d];
const rateName=['未确认下降','已确认恢复','到 500 步未恢复'];
const ratioPct=(a,n)=>n?pct(100*a/n):'—';
const stageName=j=>String(j)==='all'?'两次切换合计':'S'+(j-1)+' → S'+j;
const med=x=>{const a=x.slice().sort((u,v)=>u-v),k=Math.floor(a.length/2);return !k&&!a.length?null:a.length%2?a[k]:(a[k]+a[k-1])/2};
function episodes(d,j){
 return D.episodes.filter(x=>(d==='all'||x.d===d)&&(j==='all'||x.j===+j))
}
function describe(d,j,h){
 const e=episodes(d,j), a=dropData(d,j,h), overlap=e.filter(x=>x.diag[h].every(q=>q[2]!=null)).length;
 const rows=a.counts.map(([keep,end,open],i)=>{
   const done=e.map(row=>row.diag[h][i][2]).filter(x=>x!==null);
   return {keep,end,open,drop:end+open,n:a.N,med:med(done),both:a.both,joint:a.rec[i],overlap}
 });
 return {e,rows,n:a.N,both:a.both,joint:a.rec,overlap};
}
function rateMatrix(j,h){
 const items=rateDomains.map(d=>{
  const t=describe(d,j,h);
  const cell=(r,i)=>`<span class="rateCell a${i}">${r.drop?`<b>${ratioPct(r.end,r.drop)}</b><small>${r.end} / ${r.drop} 次</small>`:'<b>—</b><small>无持续下降</small>'}</span>`;
  return `<tr class="${d==='all'?'sum':''}"><td>${titleDS(d)}<small>${t.n} 次切换</small></td>${t.rows.map((r,i)=>'<td>'+cell(r,i)+'</td>').join('')}</tr>`;
 });
 return `<div class="scroll rateGrid"><table><thead><tr><th scope="col">数据集</th>${headings.map(x=>'<th scope="col">'+x+'</th>').join('')}</tr></thead><tbody>${items.join('')}</tbody></table></div>`;
}
function individual(e,h){
 const diag=e.diag[h]
 const desc=`<p class="context">本次切换的首批是训练第 ${e.tau} 步。下图按每个方法自己的切换前成绩求缺口。横向虚线是 ${h} 点容差，首批第 1 步仅画出，判断从第 50 步开始。</p>`;
 let body=table(['触发','截至 500 步','确认下降','确认恢复','确认间隔'],diag.map(([status,start,rec],i)=>[legend(i),rateName[status],start?'第 '+start+' 步':'—',rec?'第 '+rec+' 步':'—',rec?(rec-start)+' 步':'—']));
 body+=`<div class="chartlabel">${key()}</div><div class="plot" id="curve" role="img" aria-label="旧任务缺口实测曲线与容差"></div><details><summary>查看实测缺口和判定位置</summary>${table(['切换后步数',...headings],D.grid.map((k,t)=>[k,...idx.map(i=>{
 const [state,drop,rec]=diag[i],x=e.g[i][t],text=k===drop?'确认下降':k===rec?'确认恢复':'';
 return `${money(x,3)} 点${text?'<small class="positive">'+text+'</small>':''}`;
 })]))}</details>`;
 graph={pts:D.grid.map((k,t)=>[k,...idx.map(i=>e.g[i][t])]),unit:'点',limit:h}
 return desc+body
}
function ratePage(){
 const j=S.rphase,h=S.th,d=S.rdata,all=describe('all',j,h),info=describe(d,j,h);
 scope='非零 P3 · 旧 12 种子 · '+stageName(j)+' · '+h+' 点';
 const cfg=select('rphase','观察范围',[['all','两次切换合计'],['2','S1 → S2'],['3','S2 → S3']])+select('th','持续下降的容差',[[2,'2 点 · 预设'],[1,'1 点 · 较严'],[5,'5 点 · 较宽']]);
 let x=box('非零 P3　/　26301–26312　/　真实切换后 500 步','已经出现持续下降的旧任务，有多少次恢复了？','每个来源、种子和阶段切换算一次。先对各项旧任务计算相对于切换前的正缺口，再等权平均。只统计已经确认持续下降的切换。开发组、固定扩两次与临时读出没有这批中间成绩。',cfg);
 x+=`<div class="eq">任务恢复率 = 已确认恢复次数 ÷ 已确认持续下降次数 × 100%</div>`;
 x+=numbers(...all.rows.map((r,i)=>stat(names[i]+' · 合计',ratioPct(r.end,r.drop),r.drop?`${r.drop} 次下降，${r.end} 次恢复，${r.open} 次尚未恢复`:'没有持续下降，比例无定义')));
 x+=brief(`每隔 50 步复测一次。连续两次缺口大于 ${h} 点才确认下降，之后连续两次回到 ${h} 点以内才确认恢复。未出现持续下降的样本不计入分母，500 步内还没恢复的样本仍留在分母。`);
 x+=rateMatrix(j,h)+meta('各方法的分母可能不同。合计为总恢复次数除以总下降次数。controlled 有两种生成器，按来源计数占两份。表中横线表示没有下降样本。')+'</section>';
 x+=`<section class="panel">
 <div class="row"><h2>先看有几次下降，再看恢复</h2>${select('rdata','查看数据集',rateDomains.map(name=>[name,titleDS(name)]))}</div>
 ${meta(stageName(j)+' · '+titleDS(d)+' · '+info.n+' 次切换，按同一容差核对')}
 <div class="statesLegend"><span>未确认持续下降</span><span>下降后已恢复</span><span>到 500 步仍未恢复</span></div>
 ${info.rows.map((r,i)=>`<div class="stateLine">${legend(i)}<div class="stacks">${[r.keep,r.end,r.open].map((n,id)=>n?`<i title="${rateName[id]} · ${n} 次" class="st${id}" style="width:${100*n/r.n}%">${n/r.n>=.08?n:''}</i>`:'').join('')}</div><b>${r.n} 次</b></div>`).join('')}
 ${table(['触发','未确认下降','确认下降','已恢复','尚未恢复','恢复率','恢复时刻中位数'],info.rows.map((r,i)=>[legend(i),r.keep,r.drop,r.end,r.open,ratioPct(r.end,r.drop),r.med==null?'—':r.med+' 步']))}
 ${meta('恢复时刻从切换发生时算起，只对已经恢复的样本取中位数。未确认下降的样本不当作零步恢复，尚未恢复的样本不当作第 500 步恢复。')}
 ${brief(info.both?`在这 ${info.n} 次切换中，三组都确认下降的有 <b>${info.both} 次</b>。只对这批相同的切换，${info.rows.map((r,i)=>names[i]+' 恢复 '+r.joint+'/'+info.both+' 次').join('，')}。其中三组都在 500 步内恢复的只有 <b>${info.overlap} 次</b>。该子集按观察结果选出，仅作说明。`:'本范围没有三组共同下降的切换。无法用同一批事件比较恢复速度。')}
 </section>`;
 const matches=info.e.filter(e=>S.onlyDrop==='all'||(S.onlyDrop==='same'?e.diag[h].every(q=>q[1]!=null):e.diag[h].some(q=>q[1]!=null)));
 const ev=matches.find(e=>e.id===S.rExample)||matches[0];
 const choices=matches.map(e=>[e.id,`${datasets[e.d]}${e.d==='controlled'?' · '+e.f:''} · ${e.s} · ${stageName(e.j)}`]);
 const filters=select('onlyDrop','查看哪些切换',[['all','所有切换'],['one','至少一组持续下降'],['same','三组都持续下降']])+ (ev?select('rExample','来源、种子与切换',choices,ev.id,'sel'):'');
 x+=`<section class="panel"><div class="row"><h2>用一次真实切换复核判定</h2>${goBtn('toCurves','看该数据集的平均曲线 →')}</div><div class="ctrl">${filters}</div>
 ${ev?individual(ev,h):brief('当前条件没有相符的切换。可以切回所有切换查看实测值。')}</section>`;
 x+=`<section class="panel notes"><h2>改变容差后，结论还成立吗？</h2><p>${titleDS(d)} · ${stageName(j)}。各行用相同轨迹重新判断。比例后的括号给出恢复次数与下降次数。</p>
 ${table(['容差',...headings,'三组共同下降'],[1,2,5].map(k=>{const g=describe(d,j,k);return [k+' 点'+(k===2?' · 预设':''),...g.rows.map(r=>r.drop?ratioPct(r.end,r.drop)+' ('+r.end+'/'+r.drop+')':'—'),g.both]}))}
 <p>容差越小，轻微波动也可能被记成下降。三组恢复率高低会受容差与事件组成影响。建议同时看各组平均缺口、起点、未下降的次数和追加训练量。</p>
 <details><summary>两次切换合并的旧任务平均缺口</summary>${gapSummary()}${meta('平均缺口包含所有切换，数值越小越好。这里按数据集等权。三种方法全程各申请 109 次，但在切换后 500 步内每窗平均追加训练分别为 34.58、29.58、13.33 步。')}
 <p>以 CIFAR 的第二次切换为例，第 50 步的平均缺口已经分别为 1.249、2.439、2.870 点。EMA-R 在切换后的第 113 至 121 步才申请，此前的差距也受到旧模型状态影响。现有结果不足以证明当次编辑使恢复加速。</p></details></section>`;
 out=[['实际来源','切换','容差（点）','触发','切换次数','未确认下降','确认下降','已恢复','仍未恢复','恢复率 %','恢复时刻中位步','共同下降','共同下降中已恢复','均已恢复']];
 for(const dd of rateDomains){
   const z=describe(dd,j,h);
   z.rows.forEach((r,i)=>out.push(['P3 旧 12 种子 · '+titleDS(dd),stageName(j),h,names[i],r.n,r.keep,r.drop,r.end,r.open,r.drop?100*r.end/r.drop:'',r.med??'',r.both,r.joint,r.overlap]));
 }
 out.push([],['数据集','来源','种子','进入阶段','切换首批','容差（点）','触发','状态','确认下降步','确认恢复步',...D.grid.map(k=>'缺口 +'+k)]);
 for(const e of matches)for(const i of idx){
  const [state,u,v]=e.diag[h];out.push([datasets[e.d],e.f,e.s,'S'+e.j,e.tau,h,names[i],rateName[state],u??'',v??'',...e.g[i]])
 }
 return x;
}

