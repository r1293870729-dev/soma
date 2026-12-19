'use strict';
const D=JSON.parse(document.getElementById('payload').textContent);
const names=['EMA-R','定时','随机'],arms=['ema_R','periodic','random'],datasets={controlled:'controlled',cifar:'CIFAR / CIFAR-C',dsprites:'dSprites',shapes3d:'Shapes3D'};
const tabs=['短期探针','切换后恢复','第 3000 步','时机覆盖','编辑与参数','四数据集总览','任务恢复率'];
const codes={theta:'θ 角度',phi:'φ 角度',branch:'局部分支',class:'图像类别',x:'水平位置',y:'垂直位置',scale:'尺度',orientation:'朝向',floor_hue:'地板颜色',wall_hue:'墙面颜色',object_hue:'物体颜色',shape:'形状'};
const E=1e-9, idx=[0,1,2], ds=Object.keys(datasets), T=Object.keys(D.classes.controlled);
const mean=a=>a.reduce((p,q)=>p+q,0)/a.length,avg=a=>idx.map(i=>mean(a.map(z=>z[i]))),V=Object.values, K=Object.keys;
const money=(x,n=2)=>Math.abs(x)<.5*10**(-n)?(0).toFixed(n):x.toFixed(n), f=x=>money(x),pct=x=>f(x)+'%',sign=x=>(x>E?'+':'')+f(x), tone=x=>x>E?'positive':x< -E?'negative':'zero';
const delta=z=>z[0]-Math.max(z[1],z[2]),sum=x=>x.reduce((a,b)=>a+b,0);
const scores=values=>{let v=V(values),z=avg(v),d=v.map(delta),w=d.filter(a=>a>E).length,t=d.filter(a=>Math.abs(a)<=E).length;return {v,z,w,t,n:v.length,l:v.length-w-t,d,lead:delta(z)}};
const pack=(keys,fn)=>Object.fromEntries(keys.map(k=>[k,fn(k)]));
const pool=rows=>pack(K(rows[0]),s=>avg(rows.map(row=>row[s])));
const info=t=>t.substring(0,2)+' · '+codes[t.substring(3)];
const op=(a,b)=>[a,b], opt=(list)=>Array.isArray(list)?list:Object.entries(list);
const S={tab:5,homeDS:'controlled',when:'dev',rphase:'all',rdata:'all',rExample:'shapes3d_26301_2',onlyDrop:'all',wait:0,span:200,lag:'all',qseed:'67101',qsrc:'product_fourier',fin:'adaptive',endwait:100,ds:'controlled',st:'2',rd:'controlled',gmode:'2',th:2,cdelay:0,span2:200,horizon:200,reason:'controlled',k:'1',sel:{},target:''};
const G=id=>document.getElementById(id);
let out=[],scope='',current=null,graph=null;
const legend=(i,n=names[i])=>`<span class="flag"><i aria-hidden="true" class="dot a${i}"></i>${n}</span>`;
const key=()=>`<div class="key">${idx.map(i=>legend(i)).join('')}</div>`;
function select(id,label,options,selected=S[id],cl=''){
  return `<label class="${cl}">${label}<select id="${id}">${opt(options).map(([k,x])=>`<option value="${k}"${String(k)===String(selected)?' selected':''}>${x}</option>`).join('')}</select></label>`
}
const box=(topic,h,body,controls='')=>`<section class="panel"><div class="topic">${topic}</div><div class="row"><h2>${h}</h2>${key()}</div><p class="context">${body}</p>${controls?'<div class="ctrl">'+controls+'</div>':''}`;
const stat=(n,v,note)=>`<div class="stat"><p>${n}</p><strong>${v}</strong><small>${note}</small></div>`;
const numbers=(...x)=>`<div class="numbers" aria-live="polite">${x.join('')}</div>`;
const brief=html=>`<div class="brief">${html}</div>`;
const meta=x=>`<p class="meta">${x}</p>`;
const table=(cols,rows)=>`<div class="scroll"><table><thead><tr>${cols.map(x=>'<th scope="col">'+x+'</th>').join('')}</tr></thead><tbody>${rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')}</tbody></table></div>`;
const colors=z=>z.map((x,i)=>`<span class="a${i} ${Math.abs(Math.max(...z)-x)<=E?'best':''}">${f(x)}</span>`);
const level=(i,x,val)=>`<div class="level a${i}">${legend(i)}<div class="bar"><b style="width:${x}%"></b></div><strong>${val}</strong></div>`;
const headings=idx.map(i=>legend(i));
const header=(h,sub)=>`<div><h2>${h}</h2><p class="context">${sub}</p></div>`;
const controlsWait=[[0,'确认后立即启用'],[100,'确认后再等 100 步']];
function quick(wait,span,lag){
 const all=D.quick.flatMap(a=>a.m.filter(m=>lag==='all'||m.lag===Number(lag)).map(m=>({...m,use:arms.map(k=>a.t[wait][k].some(t=>t<=m.t&&m.t<t+span))})));
 const seeds=[...new Set(all.map(m=>m.seed))].sort();
 function agg(t){
   return pack(seeds,s=>avg(all.filter(m=>m.seed===s&&(t==='total'||t in m.tasks)).map(m=>m.use.map(use=>t==='total'?(use?m.on:m.off):(use?m.tasks[t]:m.base[t])))))
 }
 const tasks=pack(T.slice(1),t=>agg(t)),full=agg('total');
 return {full,tasks,total:all.length,hits:idx.map(i=>all.filter(r=>r.use[i]).length),base:mean(all.map(r=>r.off)),always:mean(all.map(r=>r.on))};
}
function ending(mode,wait,d){
 const active=mode==='adaptive'||mode==='fixed';
 const rows=active?pack(K(D.end[wait]),t=>pack(K(D.end[wait][t]),s=>D.end[wait][t][s][mode==='adaptive'?0:1])):D.hist[mode][d];
 return {tasks:rows,full:pool(V(rows)),active}
}
function chartDot(z,start,end){
 const x=v=>100*(v-start)/(end-start);
 return `<span class="track" aria-hidden="true"><span class="line" style="left:${x(Math.min(...z))}%;width:${x(Math.max(...z))-x(Math.min(...z))}%"></span>${z.map((v,i)=>`<i class="dot a${i}" style="left:${x(v)}%"></i>`).join('')}</span>`;
}
function ranktable(tasks,full,dsname,extra={},caption='各任务的探针表现'){
 let rows=full?{total:full,...tasks}:tasks;
 let labels=pack(K(rows),k=>k==='total'?'综合成绩':info(k)),g=pack(K(rows),k=>scores(rows[k])),all=V(g).flatMap(o=>o.z);
 let start=Math.max(0,Math.floor((Math.min(...all)-1.5)/5)*5),end=Math.min(100,5*Math.ceil((Math.max(...all)+1.5)/5));
 let n=g[K(g)[0]].n,nt=K(tasks).length,success=V(tasks).map(scores),w=sum(success.map(a=>a.w)),tie=sum(success.map(a=>a.t)),den=n*nt;
 let t=success.filter(a=>a.lead>E).length;
 let group=S.tab+'-'+dsname+'-'+(S.tab===1?S.st:S.tab===5?S.when:S.tab===2?S.fin:'');
 let first=S.sel[group]; if(!(first in rows))first=full?'total':K(tasks)[0];
 current={rows,g,labels,group,first,dsname};out=[['视图','数据来源','探针','种子','EMA-R BA %','定时 BA %','随机 BA %','EMA-R 减种子内较强对照（百分点）','EMA-R 严格第一','并列第一']];
 for(let [k,raw] of Object.entries(rows))for(let [s,v] of Object.entries(raw)){out.push([tabs[S.tab],scope,labels[k],s,...v,delta(v),+(delta(v)>E),+(Math.abs(delta(v))<=E)])}
 const trackth=`<th scope="col" class="trackcell"><div class="row"><span>${start}%</span><span>BA</span><span>${end}%</span></div></th>`;
 let body=K(g).map(k=>{
  let a=g[k],ref=k==='total'?extra.total:`${extra[k]?extra[k]+' · ':''}${D.classes[dsname][k]} 类 · 随机 ${pct(100/D.classes[dsname][k])}`;
  return `<tr class="${k==='total'?'sum':''}"><td>${labels[k]}<small>${ref||''}</small></td>${colors(a.z).map(z=>'<td>'+z+'</td>').join('')}<td class="trackcell">${chartDot(a.z,start,end)}</td><td class="${tone(a.lead)} number">${sign(a.lead)}</td><td><b>${a.w} / ${a.n}</b><small>并列 ${a.t} · 落后 ${a.l}</small></td><td class="wide-only"><div class="strip">${a.d.map(x=>`<i class="${tone(x)}"></i>`).join('')}</div></td></tr>`;
 }).join('');
 return `<section class="panel matrix"><div class="row"><h2>${caption}</h2><span class="tag">${t} / ${nt} 个任务的 EMA-R 均值严格第一</span></div>
 <p class="context">BA 为每个类别召回率的平均值。逐个任务和种子配对，共 ${den} 组。EMA-R <b class="positive">${w} 次严格第一</b>，${tie} 次并列第一，${den-w-tie} 次落后。${full?'综合行另外统计。':''}</p>
 <div class="scroll"><table aria-label="三种触发的下游任务平衡准确率"><thead><tr><th scope="col">探针任务</th>${headings.map(x=>'<th scope="col">'+x+' %</th>').join('')}${trackth}<th scope="col">均值领先<br>百分点</th><th scope="col">严格第一</th><th scope="col" class="wide-only">逐种子</th></tr></thead><tbody>${body}</tbody></table></div>
 ${meta('均值领先按 EMA-R 均值减去两个对照中较高的均值计算。严格第一逐个种子比较，平局不计胜。<span class="stripnote">小格按种子升序排列，<span class="positive">绿色为胜</span>，灰色为并列，<span class="negative">红色为落后</span>。</span>')}
 <details id="targetBlock"${S.target!==''?' open':''}><summary>按自设 BA 目标查看三组达标次数</summary><div class="diag"><label>目标 BA（%）<input id="threshold" type="number" value="${S.target}" inputmode="decimal" min="0" max="100" step="any" placeholder="0 至 100"></label><span class="small">达标指该种子的 BA 达到或超过目标。原实验没有为所有任务统一设定及格线。不同类别数的任务应分别判断。</span></div><div aria-live="polite" id="targetCount"></div></details></section>
 <section class="panel"><div class="taskinfo">${header('逐个种子核对','每格为 EMA-R 减去同一种子内较高的对照 BA，单位为百分点。')}${select('detail','查看任务',labels,first,'narrow')}</div><div id="inspect"></div></section>`;
}
function target(){
 const q=G('threshold'),host=G('targetCount');if(!q||!current)return;
 if(q.value===''||!q.validity.valid){S.target='';host.textContent=q.validity.valid?'':'请填写 0 至 100 之间的数值。';return}
 let x=Number(q.value);S.target=x;
 host.innerHTML=table(['BA ≥ '+x+'%',...headings],K(current.g).map(k=>[current.labels[k],...idx.map(i=>{let a=current.g[k],b=a.v.filter(v=>v[i]>=x).length;return b+'/'+a.n+' · '+money(100*b/a.n,1)+'%'})]));
}
function drill(){
 const k=G('detail').value,{rows,g,group}=current;S.sel[group]=k;
 let a=g[k],lab=['严格第一','并列第一','落后'],result=x=>lab[x>E?0:x< -E?2:1];
 G('inspect').innerHTML=`<div class="seedgrid">${K(rows[k]).map((s,i)=>`<div class="cell ${tone(a.d[i])}"><small>${s}</small><b>${sign(a.d[i])}</b><span>${result(a.d[i])}</span></div>`).join('')}</div>
 ${meta(`EMA-R 同时超过两组的比例为 <b>${pct(100*a.w/a.n)}</b>（${a.w}/${a.n}）。单独胜定时 ${a.v.filter(v=>v[0]-v[1]>E).length} 次，胜随机 ${a.v.filter(v=>v[0]-v[2]>E).length} 次。`)}
 <details><summary>查看逐种子的三组 BA 原值</summary>${table(['种子',...headings,'领先点数','结果'],K(rows[k]).map((s,i)=>[s,...a.v[i].map(x=>money(x,4)+'%'),money(a.d[i],4),result(a.d[i])]))}</details>`;
}
function shortPage(){
 const q=quick(S.wait,S.span,S.lag),a=scores(q.full);
 const lagname=S.lag==='all'?'第 100 与 200 步':'第 '+S.lag+' 步';
 scope=`controlled · 67101–67112 · 等待 ${S.wait} 步 · 每次 ${S.span} 步 · 切换后${lagname}`;
 const choose=select('wait','EMA-R 的启用时机',controlsWait)+select('span','额外 8 维的单次时长',Array.from({length:20},(_,i)=>op((i+1)*10,(i+1)*10+' 步')))+select('lag','切换后实测点',[['all','第 100 与 200 步'],['100','第 100 步'],['200','第 200 步']]);
 const best=K(q.tasks).map(t=>[t,scores(q.tasks[t])]).sort((a,b)=>b[1].lead-a[1].lead)[0];
 const result=a.lead>E?`比两个对照中较高的均值多 ${f(a.lead)} 个百分点。`:a.lead< -E?`比两个对照中较高的均值低 ${f(-a.lead)} 个百分点。`:'与较高的对照均值持平。';
 let x=box('CONTROLLED　/　12 个配对种子　/　补充分析','切换后，临时加开的 8 维读出有帮助吗？','同一条训练轨迹，三个策略各开启两次相同的 8 维特征，只有时机不同。分别测 S2 的两个任务和 S3 的三个任务，再按阶段等权平均。',choose);
 x+=numbers(stat('EMA-R 的综合 BA',pct(a.z[0]),'定时 '+pct(a.z[1])+'　随机 '+pct(a.z[2])),stat('综合 BA 严格第一',a.w+' <em>/ '+a.n+' 个种子</em>','并列 '+a.t+' 个，落后 '+a.l+' 个'),stat('EMA-R 启用时遇到的测量点',q.hits[0]+' <em>/ '+q.total+' 个</em>','定时 '+q.hits[1]+' 个，随机 '+q.hits[2]+' 个'));
 x+=brief(`<b>在切换后${lagname}，</b>EMA-R 的综合 BA ${result}${best[1].lead>E?`其中 ${info(best[0])} 的均值优势最大，领先 ${f(best[1].lead)} 个百分点。`:''}${q.hits[0]===q.total?'所有测量时点均处于开启期，成绩与常开相同。':q.hits[0]===0?'所有测量时点都在 EMA-R 启用期以外。':''}这些结果只适用于选中的测量点。`)+'</section>';
 x+=ranktable(q.tasks,q.full,'controlled',{total:'S2、S3 各占 50%',S2_theta:'原角度',S2_phi:'新增角度',S3_theta:'原角度',S3_phi:'延续角度',S3_branch:'新增判别'});
 x+=`<section class="panel">${header('同一条轨迹上的三种启用时刻','虚线表示真实切换，色块表示额外读出开启，圆点表示选中的探针测量时刻。下方选择只改变这张时间图。')}<div class="ctrl">${select('qseed','种子',K(q.full).map(s=>[s,s]))}${select('qsrc','生成器',[['product_fourier','product_fourier'],['mixed_harmonics','mixed_harmonics']])}</div><div id="clock"></div>${meta(`本页三组每条轨迹都启用 ${S.span*2} / 3000 步。两次切换前后采用同一模型，附加特征来自编码器隐藏层的固定正交投影，不参与训练更新。相同测量点全部关闭时综合 BA 为 ${pct(q.base)}，始终开启为 ${pct(q.always)}。`)}</section>`;
 x+=`<section class="panel notes"><h3>这组胜出能说明什么</h3><p>第 100 和 200 步各自重新拟合线性探针。启用时机决定了哪些测量点能用到额外特征。S1 在这个短期实验里没有测量，六项任务的末步结果可在「第 3000 步」查看。</p><p>这是查看初步结果后增加的诊断。20 种持续时长共用同一批实测开关分数。时间对齐能影响排名，两个点无法代表完整阶段的平均水平，也没有检验永久扩维的因果效果。</p></section>`;
 return x
}
function clock(){
 const row=D.quick.find(q=>q.s===+S.qseed&&q.src===S.qsrc),ts=arms.map(a=>row.t[S.wait][a]),ms=row.m.filter(m=>S.lag==='all'||m.lag===+S.lag);
 const px=t=>100*(t-1)/3000;
 G('clock').innerHTML=`<div class="timeline">${ts.map((arr,i)=>`${legend(i)}<div class="rail a${i}">${arr.map(t=>`<span class="open" style="left:${px(t)}%;width:${S.span/30}%"></span>`).join('')}${row.edges.map(t=>`<span class="change" style="left:${px(t)}%"></span>`).join('')}${ms.map(m=>`<span class="measure" style="left:${px(m.t)}%"></span>`).join('')}</div>`).join('')}<span class="small">训练步</span><div class="axis">${[1,1000,2000,3000].map(t=>`<span style="left:${px(t)}%">${t}</span>`).join('')}</div></div>
 ${meta('真实切换在第 '+row.edges.join(' 和第 ')+' 步。各测量点展示该阶段任务的平均 BA。')}
 ${table(['触发方式','两次启动步',...ms.map(m=>'S'+m.stage+' · 第 '+m.t+' 步')],ts.map((tt,i)=>[legend(i),tt.join(' / '),...ms.map(m=>{let on=tt.some(t=>t<=m.t&&m.t<t+S.span);return (on?'<b class="positive">开</b> ':'关 ')+pct(on?m.on:m.off)})]))}`;
}

function dropData(dsname,st,thr){
 const entries=D.drops.filter(([d,s,t])=>(d===dsname||dsname==='all')&&(st==='all'||s===+st)&&t===+thr).flatMap(r=>r[3]);
 const counts=idx.map(i=>idx.map(j=>sum(entries.filter(v=>v[i]===j).map(v=>v[3]))));
 const joint=entries.filter(v=>v[0]&&v[1]&&v[2]);
 return {counts,N:sum(counts[0]),both:sum(joint.map(v=>v[3])),rec:idx.map(i=>sum(joint.filter(v=>v[i]===1).map(v=>v[3])))}
}
function rates(group){
 const {counts,N,both,rec}=group;
 return table(['方式','切换次数','未持续下降','下降后恢复','未确认恢复','下降后恢复比例','三组都下降时恢复'],idx.map(i=>{
  let [keep,recover,censor]=counts[i],den=recover+censor;
  return [legend(i),N,keep,recover,censor,den?recover+'/'+den+' · '+money(100*recover/den,1)+'%':'无下降样本',both?rec[i]+' / '+both:'无共同下降']
 }))
}
function recovery(){
 const r=D.rec[S.rd][S.st],tasks=pack(K(r),t=>r[t][1]),notes=pack(K(r),t=>r[t][0]==='old'?'旧任务':'新阶段');
 const g=D.gaps[S.rd][S.st],ga=avg(V(g)),n=V(g).filter(v=>v[0]<Math.min(v[1],v[2])-E).length;
 const old=avg(K(r).filter(t=>r[t][0]==='old').map(t=>avg(V(tasks[t])))),arrive=avg(K(r).filter(t=>r[t][0]!=='old').map(t=>avg(V(tasks[t]))));
 const cfg=select('rd','数据集',datasets)+select('st','观察哪次切换',[['2','S1 → S2'],['3','S2 → S3']])+select('th','持续下降的容差',[[1,'1 个百分点'],[2,'2 个百分点 · 主口径'],[5,'5 个百分点']]);
 scope=`旧 P3 · ${datasets[S.rd]} · 切入 S${S.st} 后 500 步 · 26301–26312`;
 let x=box('四数据集　/　旧 12 种子　/　原 P3 轨迹复测','切换后 500 步，旧任务保住了吗？','按原实验等待 100 步，三组全程申请次数相同。旧任务在原样本池复测，新阶段任务从首次到达开始测量。下方数据与短期额外读出分开统计。',cfg);
 let pair=(a,s='%')=>'定时 '+f(a[1])+s+'　随机 '+f(a[2])+s;
 x+=numbers(stat('EMA-R 旧任务平均缺口 ↓',money(ga[0],3)+' <em>点</em>','定时 '+money(ga[1],3)+'　随机 '+money(ga[2],3)),stat('旧任务平均 BA ↑',pct(old[0]),pair(old)),stat('新阶段平均 BA ↑',pct(arrive[0]),pair(arrive)));
 x+=brief(`这个切换中，EMA-R 有 <b>${n}/12 个种子</b>的旧任务缺口严格最小。缺口按每项旧任务从本组切换前基准下降的部分计算，进步记为零，再按时间加权。各组起点会有差异。`)+'</section>';
 x+=`<section class="panel">${header('旧任务下降后，是否恢复？','按 50 步间隔的观测点判定。连续两次缺口大于 '+S.th+' 点算持续下降，之后连续两次回到容差内算恢复。未持续下降的轨迹单独保留。')}
 <h3 style="margin-top:16px">${datasets[S.rd]} · 进入 S${S.st}</h3>${rates(dropData(S.rd,S.st,S.th))}
 <h3 style="margin-top:18px">四个数据集 · 两次切换合计</h3>${rates(dropData('all','all',S.th))}
 ${meta('本表按来源和切换次数计数。controlled 有两种生成器，共 48 次切换，其他三个数据集各 24 次。三组都下降时的恢复次数使用同一批事件作为分母。调节容差只改变下降与恢复判定，不改变 BA。未确认恢复指截至第 500 步。')}</section>`;
 x+='<section class="panel row"><h3>比较四组恢复率与逐次事件</h3>'+nextRate()+'</section>';
 const tab=ranktable(tasks,null,S.rd,notes,'各探针在观察窗内的平均 BA');
 const choice={gap:'旧任务平均缺口 ↓',...pack(K(r),t=>info(t)+' · '+notes[t]+' BA')};
 const series=S.sel['line'+S.rd+S.st]||'gap';
 x+=`<section class="panel"><div class="taskinfo">${header('各测量点的变化','横轴为进入新阶段后的更新步数。0 表示切换前，1 表示第一个新批次。') }${select('line','曲线指标',choice,series,'narrow')}</div><div id="seriesPlot"></div></section>`;
 x+=tab;
 x+=`<section class="panel notes">${header('跨数据集复核 · 两次切换等权合并','先在种子内合并生成器和两次切换，再按数据集等权。表中为旧任务平均缺口，越小越好。')}
 ${gapSummary()}${meta('同一批种子编号同时出现在四个数据集，48 组不能当作 48 次相互独立的重复。各组在切换前已经可能接受不同编辑，无法将差异完全归因于当次报警。')}</section>`;
 return x
}
function gapSummary(){
 let rows=ds.map(d=>{
   const v=V(pool(V(D.gaps[d]))),z=avg(v);return {d,z,w:v.filter(([x,y,z])=>x<Math.min(y,z)-E).length}
 });
 return table(['数据集 · 点 ↓',...headings,'EMA-R 严格最小'],[...rows.map(({d,z,w})=>[datasets[d],...z.map(u=>money(u,3)),w+'/12']),['四域等权',...avg(rows.map(r=>r.z)).map(u=>money(u,3)),sum(rows.map(r=>r.w))+'/48']])
}
function changeLine(){
 const id=G('line').value, isGap=id==='gap';S.sel['line'+S.rd+S.st]=id;
 const pts=isGap?D.gapSeries[S.rd][S.st]:D.rec[S.rd][S.st][id][2];
 const unit=isGap?'点':'%';
 const label=isGap?'旧任务平均缺口':info(id)+' 平衡准确率';
 G('seriesPlot').innerHTML=`<div class="chartlabel">${key()}</div><div class="plot" id="curve" role="img" aria-label="${label}随训练步数变化"></div>${meta(`纵轴为${label}（${unit}），每个标记为 12 个种子的实测均值。仅连接相邻观测点，曲线中间没有额外实测。${!isGap&&pts[0][0]===1?'此任务随新阶段到达，从第 1 步开始。':''}`)}<details><summary>逐点读数</summary>${table(['切换后步数',...headings],pts.map(z=>[z[0],...z.slice(1).map(v=>money(v,3)+unit)]))}</details>`;
 graph={pts,unit};plot();
}
function plot(){
 const host=G('curve');if(!host||!graph)return;
 const {pts,unit}=graph,W=host.clientWidth;if(W<100)return;
 const H=W<580?235:260,L=56,R=20,top=18,bot=36;
 const v=pts.flatMap(p=>p.slice(1)),min=Math.min(...v),max=Math.max(...v,graph.limit??-Infinity),range=Math.max(.025,max-min),lo=graph.limit==null?Math.max(0,min-.13*range):0,hi=Math.min(100,max+.13*range);
 const x=t=>L+(W-L-R)*t/500,y=t=>H-bot-(H-bot-top)*(t-lo)/(hi-lo);
 let str='';
 for(let i=0;i<=4;i++){
  let p=lo+(hi-lo)*i/4;
  str+=`<line x1="${L}" y1="${y(p)}" x2="${W-R}" y2="${y(p)}" stroke="var(--line)"/><text x="${L-8}" y="${y(p)+4}" text-anchor="end">${money(p,range<.06?3:range<1?2:1)}</text>`;
 }
 for(let t of (W<425?[0,100,200,300,400,500]:W<700?[0,100,200,300,400,500]:[0,50,100,150,200,250,300,350,400,450,500])){
   str+=`<text x="${x(t)}" y="${H-9}" text-anchor="middle">${t===0?pts[0][0]:t}</text>`;
 }
 if(graph.limit!=null)str+=`<line x1="${L}" x2="${W-R}" y1="${y(graph.limit)}" y2="${y(graph.limit)}" stroke="var(--dim)" stroke-dasharray="6 5"/>`;
 for(let i of [2,1,0]){
   const color='var(--c'+i+')';
   str+=`<polyline fill="none" stroke="${color}" stroke-width="${i===0?2.7:2}" stroke-linejoin="round" stroke-dasharray="${['none','7 4','3 4'][i]}" points="${pts.map(p=>[x(p[0]),y(p[i+1])].join(',')).join(' ')}"/>`;
   for(let p of pts){
    const a=x(p[0]),b=y(p[i+1]),mark=i===0?`<circle cx="${a}" cy="${b}" r="3.3"/>`:`<rect x="${a-3.6}" y="${b-3.6}" width="7.2" height="7.2" transform="rotate(${i===2?45:0} ${a} ${b})"/>`;
    str+=`<g fill="${color}"><title>${names[i]} · 第 ${p[0]} 步 · ${money(p[i+1],4)}${unit}</title>${mark}</g>`;
   }
 }
 host.innerHTML=`<svg width="${W}" height="${H}" aria-hidden="true">${str}</svg>`
}
function finPage(){
 const active=['adaptive','fixed'].includes(S.fin);if(S.fin==='fresh'||active)S.ds='controlled';
 const cfg=select('fin','实验与种子组',[['adaptive','新 controlled · 自适应读出'],['fixed','新 controlled · 固定增加 8 维'],['used','原 P3 · 四域旧 12 种子'],['dev','原 P3 · 开发 3 种子'],['fixedDev','固定扩两次 · 开发 3 种子'],['fixedCheck','固定扩两次 · 旧 12 种子'],['fresh','原 P3 · controlled 复核 12 种子']])
 +(active?select('endwait','EMA-R 时机',controlsWait):S.fin==='fresh'?'':select('ds','数据集',datasets));
 const q=ending(S.fin,S.endwait,S.ds),a=scores(q.full),type={fixedDev:'9001–9003 · 固定扩两次 · 选参',fixedCheck:'26301–26312 · 固定扩两次',dev:'9001–9003 · 参与过选参',used:'26301–26312 · 旧种子',fresh:'48101–48112 · 仅 controlled',adaptive:'67101–67112 · 自适应',fixed:'67101–67112 · 统一加 8 维'}[S.fin];
 let x=box(datasets[S.ds]+'　/　'+type,'训练结束后，各任务还读得出来吗？',active?'这里测量第 3000 步的六项任务，按任务等权平均。自适应读出可以选取不同维数，统一加 8 维用于核对同宽度下的时机差异。':forced(S.fin)?'两次申请都扩维，最终 10 维，零惩罚。CIFAR 的首次申请通过到期兜底。':'原 P3 训练中的编辑会改变后续模型。EMA-R 确认后等 100 步再发出申请。这里按任务等权平均，选择不同数据集可核对任务定义和随机参考。',cfg);
 scope=type+' · '+datasets[S.ds]+' · 第 3000 步 · 等待 '+(active?S.endwait:100)+' 步';
 const w=V(q.tasks).map(scores).filter(b=>b.lead>E).length,nt=K(q.tasks).length;
 x+=numbers(stat('EMA-R 末步综合 BA',pct(a.z[0]),'定时 '+pct(a.z[1])+'　随机 '+pct(a.z[2])),stat('综合 BA 严格第一',a.w+' <em>/ '+a.n+' 个种子</em>','平局 '+a.t+' 个，落后 '+a.l+' 个'),stat('各探针均值严格第一',w+' <em>/ '+nt+' 项</em>','对较高的综合均值 '+sign(a.lead)+' 点'));
 if(active){
  let z=S.fin==='fixed'?[8,8,8]:avg(V(D.width[S.endwait]));
  let base=[2,3].map(i=>mean(V(D.end[S.endwait]).flatMap(ts=>V(ts).map(v=>v[i][0]))));
  x+=brief('三组平均新增维数依次为 <b>'+z.map(f).join('、')+'</b>。仅原 8 维的 BA 为 '+pct(base[0])+'，固定随机投影加 8 维为 '+pct(base[1])+'。'+(S.fin==='adaptive'&&S.endwait===100?'原定主比较对定时、随机的配对符号检验均未达到预定门槛。':'这是补充比较。末步成绩同时受新增特征的方向与时机影响。'))
 }else if(forced(S.fin)){
  x+=brief(S.fin==='fixedDev'?'这批 3 个种子参与了规则筛选，结果用于开发。':'对照同一固定扩维规则的 12 个旧种子。')
 }else{
  x+=brief(S.fin==='dev'?'开发组三个种子也参与了触发规则与惩罚系数筛选。这里的领先可用于提出假设，不宜直接推广。':S.fin==='fresh'?'这批新种子只复核 controlled，其余数据集没有对应复核成绩。':'旧 12 种子覆盖全部 22 项探针，已用于前期分析。不同任务的类别数和强弱项不同，请在同一行比较。')
 }
 x+='</section>'+ranktable(q.tasks,q.full,S.ds,{total:nt+' 项任务等权'},'第 3000 步 · 逐项成绩');
 let rows=[];
 for(let co of ['dev','used','fresh']){
  let teams=V(D.hist[co]),v=teams.map(t=>scores(pool(V(t)))),ts=teams.flatMap(r=>V(r).map(scores)),n=sum(v.map(a=>a.n)),m=sum(ts.map(a=>a.n));
  rows.push([{used:'四域旧 12 种子',dev:'四域开发 3 种子',fresh:'controlled 复核 12 种子'}[co],sum(v.map(o=>o.w))+'/'+n,ts.filter(o=>o.lead>E).length+'/'+ts.length,sum(ts.map(o=>o.w))+'/'+m])
 }
 x+=`<section class="panel">${header('原 P3 归档 · 三种胜出统计','每一列都要求 EMA-R 同时严格超过定时和随机。开发组参与了参数筛选。')}
 ${table(['归档组','数据集 × 种子综合','探针均值','探针 × 种子'],rows)}
 ${meta('三组不能合并成一批独立重复。原 P3 是实际在线编辑，67101–67112 上检查的附加读出保持主干不变。两者不能拼成一条训练曲线。')}</section>`;
 return x
}
function covData(delay,horizon,span){
 return D.cv.filter(r=>+r[2]===+delay&&+r[3]===+horizon&&+r[4]===+span).map(([co,d,,,,raw,N,act])=>({co,d,raw,N,act,a:scores(raw)}))
}
function coverage(){
 const cfg=select('cdelay','启用时机',controlsWait)+select('span2','每次启用',[[100,'100 步'],[200,'200 步']])+select('horizon','切换后观察期',[[100,'100 步'],[200,'200 步'],[500,'500 步']]);
 const a=covData(S.cdelay,S.horizon,S.span2),rows=ds.map(d=>a.find(r=>r.co==='old'&&r.d===d)),nw=a.find(r=>r.co==='new'),win=sum(rows.map(r=>r.a.w)),m=avg(rows.map(r=>r.a.z));
 scope=`时机回放 · 延迟 ${S.cdelay} · 持续 ${S.span2} · 窗口 ${S.horizon}`;
 out=[['来源','数据集','种子','EMA-R 覆盖率 %','定时覆盖率 %','随机覆盖率 %','严格第一']];
 for(let r of a)for(let [s,z] of Object.entries(r.raw))out.push([scope+' · '+r.co,r.d,s,...z,+(delta(z)>E)]);
 let x=box('四数据集　/　相同轨迹的时机回放','触发后，额外资源覆盖了多少切换后的时间？','在真实切换后的指定步数内，逐步检查附加特征是否处于开启状态。每段的覆盖步数除以窗口长度，两次切换等权。没有在这些窗口内逐步重新训练探针。',cfg);
 x+=numbers(stat('旧四域平均覆盖率',pct(m[0]),'定时 '+pct(m[1])+'　随机 '+pct(m[2])),stat('EMA-R 覆盖率严格第一',win+' <em>/ 48 组</em>','数据集与种子配对'),stat('新 controlled 覆盖率',pct(nw.a.z[0]),'另计 '+nw.a.w+' / 12 组严格第一'));
 x+=brief('<b>覆盖率只说明时机。</b> 训练到结尾才知道 EMA-R 的总申请次数，定时与随机按同样的次数回放。旧模型已受原编辑影响，这里换算不同时间表，不改变模型。')+'</section>';
 x+=`<section class="panel">${header('旧四域 · 配对覆盖率','每个小图都用 0–100% 的相同尺度。每个数据集包含 12 个配对种子。')}<div class="columns">${rows.map(r=>`<div style="padding:18px 0"><div class="row"><h3>${datasets[r.d]}</h3><span class="tag">严格第一 ${r.a.w}/12</span></div>${r.a.z.map((z,i)=>level(i,z,pct(z))).join('')}${meta(`三组各平均申请 ${f(r.N)} 次，启用 ${money(r.act,1)} 步。`)}</div>`).join('')}</div></section>`;
 x+=`<section class="panel">${header('换成更长的窗口，排名是否改变？','同一启用时长下，按数据集等权。表中只统计旧四域。')}${table(['观察期',...headings,'覆盖率严格第一'],[100,200,500].map(h=>{let v=covData(S.cdelay,h,S.span2).filter(r=>r.co==='old');return [h+' 步',...avg(v.map(r=>r.a.z)).map(pct),sum(v.map(r=>r.a.w))+'/48']}))}
 ${meta('旧四域读取 180 条已有轨迹，controlled 的两个生成器先在种子内平均。新 controlled 使用 24 条无编辑轨迹。两个实验分开统计。')}</section>`;
 return x
}

function editPage(){
 const g=[['standard1','常规扩 1 维'],['directed1','定向扩 1 维'],['directed2','定向扩 2 维'],['directed4','定向扩 4 维'],['mse_selected','验收后实际策略']];
 const ee=D.effect;
 scope='controlled · 原生编辑 · 等待100步';
 out=[['触发','保留原状','同宽训练','接受扩维','接受率 %',...g.map(([k,v])=>v+' 相对同宽 MSE 改善 %')],...idx.map(i=>[names[i],...D.counts[i],100*D.counts[i][2]/48,...g.map(([k])=>ee[k][i])])];
 let x=box('CONTROLLED　/　144 个独立快照申请　/　局部比较','申请之后，真的需要永久扩维吗？','确认后等待 100 步。每种策略 48 次申请，单独比较保持、同宽训练和扩维。每个候选统一重置优化器，暖启动 20 步。通过的编辑没有串联写回整条训练路径。');
 x+=table(['触发方式','保留原状','同宽训练','接受扩维','接受率'],idx.map(i=>[legend(i),...D.counts[i],pct(100*D.counts[i][2]/48)]));
 x+=brief('EMA-R 在 48 次申请中保留了 <b>5 次扩维</b>。另有 33 次只继续训练同宽模型。报警提示值得检查的时机，是否多加一个坐标需要再次验收。')+'</section>';
 x+=`<section class="panel">${header('相对同宽训练，重构 MSE 改善了多少？','在申请后第 20 步的数据分布上使用独立样本评价。正数表示误差下降，负数表示误差上升。此处为相对百分比。')}
 ${table(['候选操作',...headings],g.map(([k,v])=>[v,...ee[k].map(x=>`<span class="${tone(x)}">${x>0?'+':''}${money(x,4)}%</span>`)]))}
 ${meta('定向扩 4 维单独比较时在 EMA-R 申请处有更大的平均改善。但验收后的实际选择相对同宽训练并未改善。各组申请时的样本难度可能不同，不能据此认定哪组完整训练的 MSE 最低。')}</section>`;
 let h={controlled:128,cifar:4096,dsprites:8192,shapes3d:4096}[S.reason],k=+S.k,P=k*(3*h+2),cost=.00016*(Math.log((5+k)/5)+.5*P*Math.log(2048))/2048;
 x+=`<section class="panel notes">${header('P3 扩维成本','单节点、零条边。这里在共享维数 d = 4 时计算原生扩维的额外代价。临时读出的开关没有这笔费用。')}
 <div class="ctrl">${select('reason','模型骨干',datasets)}${select('k','增加共享维数',[[1,'+1 维'],[2,'+2 维'],[4,'+4 维']])}</div>
 ${numbers(stat('骨干投影宽度 h',h,'由数据集模型决定'),stat('新增有效参数',P.toLocaleString('zh-CN'),'每维 3h + 2 个'),stat('扩维罚分',money(cost,7),'加到候选目标中'))}
 <div class="eq">费用 = 0.00016 × [ ln((d + k + 1) / (d + 1)) + k × (3h + 2) × ln(2048) / 2 ] / 2048</div>
 <p>增加一个共享维度会增加两个后验头的各 h + 1 个权重和偏置，以及解码端 h 个有效参数。第一项反映共享维数本身的成本，第二项按新增有效参数计费。单节点时图结构没变，节点和边不会被重复计价。</p>
 <p>2048 是沿用的参考规模。系数 0.00016 来自 0.01 × 2048 ÷ (1000 × 128)，按名义阶段样本数摊分，并在开发集上筛选。它属于工程选择。图像模型增加 2 或 4 维的数值只演示公式，原四域 P3 每次申请只加 1 维。</p>
 <details><summary>三种验收方式的适用范围</summary><p><b>原 P3 在线编辑</b>　取编辑前和同宽预热后更小的目标值，减去扩维后目标。改善严格超过成本才扩维，未通过时部署同宽预热分支。</p>
 <p><b>局部编辑检查</b>　先在 256 行数据中选择损失接近最优、宽度更小的候选。另用 256 行确认，扣费后的改善对编辑前和同宽分支都要超过两个配对标准误。这个门槛是开发保护规则。</p>
 <p><b>新 controlled 的附加读出</b>　末步自适应方案按附加头的实际参数量另算成本。短期读出只按日程开启同一组固定的正交特征，不比较结构罚分。</p></details></section>`;
 x+=`<div class="columns"><section class="panel notes"><h3>为什么从 4 + 4 维开始？</h3>
 <p>四个数据集用同一套初始潜变量预算。共享 c 为 4 维，私有 r 为 4 维。这便于比较三种时机，但没有证明每个数据集的最优宽度都是 8。</p>
 <p>从同种子的 1 + 4 维模型补齐三个共享坐标。均值头新增权重用标准差 0.005 的零均值正态分布，偏置为零。对数方差头权重为零，偏置 ln(0.1²)，和共享先验的初始尺度一致。</p>
 <p>解码端新输入列置零，避免刚扩维就改变旧重构。定向扩维另用隐藏层中旧潜变量未解释的方向初始化均值，解码列仍从零开始。</p>
 <details><summary>训练目标和优化器</summary><p>高斯重构 NLL + 0.01 KL + 0.1 分离项 + 0.1 使用项。σ = 0.1。单节点时使用项为零。Adam 主训练 3000 步，每批 128，学习率 0.001。候选预热每批 64，学习率 0.00025。</p></details>
 </section><section class="panel notes"><h3>EMA-R 何时提出申请？</h3>
 <p>不读取阶段标签。使用 64 维、64 行的白化残差窗口，前 20 批初始化，EMA 更新率 0.005，收缩系数 0.1。MP 参照边缘为 4。</p><div class="eq">R = ln(max(λmax, 10⁻¹²) / 4)</div>
 <p>每 10 步组成一块。以较早 20 块的中位数与 MAD 估计基准和尺度，最近两个块取较小均值，要求两块都偏高。</p>
 <div class="eq">S = [ min(b₁, b₂) − 中位数 ] / max(1.4826 MAD, 10⁻⁶)</div>
 <p>S 超过 6.96177 才能确认，取自 3780 条校准记录的 99.9% 分位。实际申请至少相隔 320 步。定时与随机只获得本条轨迹申请总数，未获得报警时刻。该总数需整条轨迹结束后才能确定。</p>
 </section></div>`;
 return x
}
const domainOrder=['controlled','dsprites','shapes3d','cifar'];
// INSERT-OVERVIEW
// INSERT-RATES
function render(){
 graph=null;current=null;
 G('tabs').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(S.tab===Number(b.dataset.page))));
 G('view').innerHTML=[shortPage,recovery,finPage,coverage,editPage,homePage,ratePage][S.tab]();
 if(current){drill();target()}
 if(S.tab===0)clock();
 if(S.tab===1)changeLine();if(S.tab===6)plot();
}
function csvDownload(){
 let rows=out.map(r=>r.slice());
 const targetValue=S.target;
 if(current&&targetValue!==''){
  rows[0].push(...names.map(m=>m+' ≥ '+targetValue+'%'));
  for(let i=1;i<rows.length;i++)rows[i].push(...rows[i].slice(4,7).map(x=>+(x>=Number(targetValue))));
 }
 if(S.tab===1){
   rows.push([],['持续下降容差',S.th,'数据集',datasets[S.rd],'切入阶段','S'+S.st],['触发','未持续下降','已恢复','未确认恢复']);
   const a=dropData(S.rd,S.st,S.th);a.counts.forEach((t,i)=>rows.push([names[i],...t]));
   rows.push([],[G('line').selectedOptions[0].textContent,...names],['切换后步数',...names],...graph.pts);
 }
 const data='\uFEFF'+rows.map(r=>r.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(',')).join('\r\n');
 const url=URL.createObjectURL(new Blob([data],{type:'text/csv;charset=utf-8;'})),a=document.createElement('a');
 a.href=url;a.download='SOMA-EMA-R-'+tabs[S.tab]+'.csv';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),2500)
}
// INSERT-ROUTING
G('view').addEventListener('input',e=>{if(e.target.id==='threshold')target()});
G('view').addEventListener('change',e=>{
 const {id,value}=e.target;
 if(id==='threshold')return;
 if(id==='detail'){drill();return}
 if(id==='line'){changeLine();return}
 if(!(id in S))return;
 S[id]=typeof S[id]==='number'?Number(value):value;
 if(id==='qsrc'||id==='qseed'){clock();return}
 const before=e.target.getBoundingClientRect().top;
 render();
 if(G(id)){G(id).focus({preventScroll:true});if(before>0)window.scrollBy(0,G(id).getBoundingClientRect().top-before)}
});
G('download').addEventListener('click',csvDownload);
window.addEventListener('resize',()=>requestAnimationFrame(plot));
render();

