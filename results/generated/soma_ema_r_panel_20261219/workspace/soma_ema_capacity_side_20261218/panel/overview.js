const timeLabels={
 dev:'P3 验收 · 开发 3 种子',used:'P3 验收 · 旧 12 种子',
 fixedDev:'固定扩两次 · 开发 3 种子',fixedCheck:'固定扩两次 · 旧 12 种子',
 '2':'P3 旧 12 种子 · 进入 S2 后 500 步','3':'P3 旧 12 种子 · 进入 S3 后 500 步'
};
const isWindow=q=>q==='2'||q==='3';
const forced=q=>q==='fixedDev'||q==='fixedCheck';
const isDev=q=>q==='dev'||q==='fixedDev';
const variant=q=>isDev(q)?'9001–9003':'26301–26312';
function inScope(d,where){
 const base=isWindow(where)?pack(K(D.rec[d][where]),t=>D.rec[d][where][t][1]):D.hist[where][d];
 const byTask=V(base).map(scores),n=byTask.length,whole=pool(V(base));
 return {d,base,whole,n,a:scores(whole),success:byTask.filter(x=>x.lead>E).length,first:sum(byTask.map(x=>x.w)),ties:sum(byTask.map(x=>x.t))};
}
const goBtn=(s,text)=>`<button type="button" data-go="${s}">${text}</button>`;
const nextRate=()=>goBtn('rates','查看任务恢复率 →');
function compareTop(groups){
 const sets=groups.map(k=>domainOrder.map(d=>inScope(d,k)));
 const w=sets.map(v=>v.filter(row=>row.a.lead>E).length);
 const chosen=groups.indexOf(S.when);
 const fallback=forced(S.when);
 const detail=fallback?'每条轨迹都从 8 维扩到 10 维，两次 Grow 都直接接受，P3 系数为 0。CIFAR 的首次申请均由第 1650 步截止兜底，成绩包含兜底策略的影响。':'两批都用同一个 P3 系数 0.00016、初始共享 4 维和私有 4 维。信号只检测上升，确认后等 100 步。没有截止兜底，申请不保证扩维。';
 const note=fallback?'开发组先从 16 条规则中选出四个数据集都领先的方案。换成旧 12 个种子后，只在 CIFAR 的末步 BA 均值领先。':'开发组参与过 24 组方向、延迟与惩罚系数组合的筛选。两组候选完成全部四个数据集，最终按预定顺序选择了这一组。旧 12 个种子的结果此前也已查看。';
 return `<div class="twin">${sets.map((xx,j)=>`<button type="button" data-batch="${groups[j]}" aria-pressed="${chosen===j}"><span><b>${j?'旧种子复查':'开发筛选'}</b> · ${j?'12':'3'} 个种子</span><strong>${w[j]} / 4 <small>个数据集均值第一</small></strong><span>逐种子同时胜两组　${sum(xx.map(x=>x.a.w))} / ${sum(xx.map(x=>x.a.n))}</span></button>`).join('')}</div>
 <p class="meta">两列均为第 3000 步的多任务平均 BA。选择上方批次可切换下方的种子与任务明细。每列加粗值表示该数据集三组中的最高均值。</p>
 <div class="homegrid twinCards">${domainOrder.map((d,j)=>{
 const a=sets[0][j].a,b=sets[1][j].a;
 const item=(z,i,h)=>`<b class="a${i} ${h===chosen?'chosen':''} ${Math.abs(Math.max(...z)-z[i])<=E?'best':''}">${pct(z[i])}</b>`;
 return `<button type="button" data-domain="${d}" aria-pressed="${d===S.homeDS}" aria-controls="homeDetail">
 <span class="homehd">${datasets[d]}<span>${sets[0][j].n} 项</span></span>
 <span class="dualrow dim"><span>触发</span><span>开发 3</span><span>旧 12</span></span>
 ${idx.map(i=>`<span class="dualrow">${legend(i)}${item(a.z,i,0)}${item(b.z,i,1)}</span>`).join('')}
 <span class="dualrow homefoot"><span>领先点数</span><b class="${tone(a.lead)}">${sign(a.lead)}</b><b class="${tone(b.lead)}">${sign(b.lead)}</b></span>
 <span class="dualrow dim"><span>种子内胜</span><span>${a.w}/3</span><span>${b.w}/12</span></span>
 <span class="homeaction">${d===S.homeDS?'当前明细 ↓':'查看探针 →'}</span></button>`
 }).join('')}</div>
 ${meta('领先点数按 EMA-R 减去定时、随机中较高的均值计算。种子内胜要求同一个种子下同时超过两个对照。')}
 ${brief('<b>开发结果可以展示。</b> '+note+' 可以用开发结果说明找到了可行候选。是否能推广，还需要把没有参与选参的重复实验单独列出来。')}
 <details><summary>核对设置、申请与实际接受次数</summary><p>${detail}</p>
 ${table(['批次','数据集','EMA-R 申请','其中兜底','实际扩维'],groups.flatMap((g,h)=>domainOrder.map(d=>{let [n,k,ddl]=D.requests[g][d];return [h?'旧 12':'开发 3',datasets[d],n,ddl,k]})))}
 ${meta('每个种子下 controlled 含两个生成器，故其申请次数会多一倍。'+(fallback?'这一组验证固定扩维预算下的时机，不能说明 P3 验收有效。':'独立增加的 48101–48112 只评了 controlled。EMA-R、定时、随机的 BA 依次为 84.54%、84.97%、83.50%，EMA-R 在 4/12 个种子同时领先。按原方案到此停止，其他三个数据集没有这一批新种子的末步成绩。'))}</details>`;
}
function homePage(){
 const rows=domainOrder.map(d=>inScope(d,S.when)),q=rows.find(r=>r.d===S.homeDS),to=sum(rows.map(a=>a.n));
 const regular=!isWindow(S.when),period=timeLabels[S.when]+(regular?' · 第 3000 步':'');
 const plus=ending('adaptive',100,'controlled'),a=scores(plus.full), groups=forced(S.when)?['fixedDev','fixedCheck']:['dev','used'];
 const extra=regular?{total:q.n+' 项任务等权'}:{total:'已到达任务等权',...pack(K(q.base),t=>D.rec[q.d][S.when][t][0]==='old'?'旧任务':'新阶段')};
 scope=`${period} · ${variant(S.when)} · ${datasets[q.d]}`;
 const cfg=select('when','当前明细与实验设置',['dev','used','fixedDev','fixedCheck','2','3'].map(x=>[x,timeLabels[x]]))+
  (regular?goBtn('otherMode',forced(S.when)?'对照非零 P3 验收':'对照固定两次扩维'):'')+nextRate();
 let page=box(regular?'第 3000 步　/　'+(forced(S.when)?'固定两次扩维':'P3 在线验收'):'P3 在线验收　/　旧 12 种子',
 regular?'四个数据集都领先的结果，换一批种子还能保持吗？':'进入新阶段后，各数据集能读出哪些任务？',
 regular?'比较同一方案在两批种子上的表现。开发组用来选择参数，旧 12 个种子用于检查结果能否重现。每个数据集的各项任务等权。':'选择真实切换后 500 步内的测量点。旧任务从第 0 步、新阶段任务从第 1 步起分别计算时间平均 BA，再对已到达任务等权。',cfg);
 if(regular)page+=compareTop(groups);
 else{
 page+=numbers(
  stat('综合 BA 严格第一',sum(rows.map(r=>r.a.w))+' <em>/ 48</em>','按数据集 × 种子比较'),
  stat('探针均值严格第一',sum(rows.map(r=>r.success))+' <em>/ '+to+'</em>','每项取 12 个种子的均值'),
  stat('逐项配对严格第一',sum(rows.map(r=>r.first))+' <em>/ '+12*to+'</em>','按任务 × 种子比较，并列 '+sum(rows.map(r=>r.ties))+' 次'));
 page+=`<div class="homegrid" aria-label="四组探针成绩">${rows.map(r=>`<button type="button" data-domain="${r.d}" aria-pressed="${r.d===q.d}" aria-controls="homeDetail"><span class="homehd">${datasets[r.d]}<span>${r.n} 项</span></span>${idx.map(i=>`<span class="homescore">${legend(i)}<b class="a${i} ${Math.abs(r.a.z[i]-Math.max(...r.a.z))<E?'best':''}">${pct(r.a.z[i])}</b></span>`).join('')}<span class="homefoot">综合第一 <b>${r.a.w}/12</b>　逐项第一 <b>${r.first}/${r.n*12}</b></span><span class="homeaction">${r.d===q.d?'当前明细 ↓':'查看探针 →'}</span></button>`).join('')}</div>`
 }
 page+='</section>';
 page+=`<section class="panel"><div class="topic">单独评价　/　P3 旧 12 种子　/　切换后 500 步</div><div class="row"><h2>发生持续下降后，任务恢复了吗？</h2>${nextRate()}</div>
 <p class="context">下面只用 26301–26312 的非零 P3 轨迹，不随上方末步批次变化。每格为恢复次数占持续下降次数的比例。这里合并两次切换，采用 2 点容差。</p>
 ${rateMatrix('all',2)}${meta('CIFAR 的 EMA-R 在 24 次切换中没有确认持续下降，恢复率无分母。四个数据集按切换计数汇总，只有 13 次三组共同下降。')}</section>`;
 page+=`<section class="panel homeadaptive"><div><div class="topic">独立实验　/　67101–67112</div><h3>自适应读出 · 第 3000 步 · 等待 100 步</h3>
 <p class="context">本轮新增 8 维临时读出和自适应读出均只在 controlled 上测了探针。其他三个数据集有 P3 任务成绩和时机覆盖率。四数据集上的立即启用 200 步回放中，EMA-R 在 47/48 组的切换后 200 步覆盖率最高，覆盖率只衡量资源启用的时机。</p>
 <div class="row homeresult">${idx.map(i=>`<span>${legend(i)} <b>${pct(a.z[i])}</b></span>`).join('')}<span>严格第一 <b>${a.w}/12</b></span></div></div><div class="row">${goBtn('adaptive','查看六项探针 →')}${goBtn('cov','查看四组时机覆盖 →')}</div></section>`;
 page+=`<div class="row" id="homeDetail"><h2>${datasets[q.d]} · ${period}</h2><div class="row">${goBtn('top','返回四组总览 ↑')}${goBtn('recover','旧 12 种子恢复曲线 →')}</div></div>`;
 page+=ranktable(q.base,q.whole,q.d,extra,'各任务 BA 与胜出次数');
 const items=rows.flatMap(r=>K(r.base).map(t=>{let m=scores(r.base[t]);return [datasets[r.d],info(t),...colors(m.z),`<span class="${tone(m.lead)}">${sign(m.lead)}</span>`,m.w+' / '+m.t+' / '+m.l]}));
 page+=`<section class="panel"><details class="allTasks"><summary>展开当前批次的全部 ${to} 项探针</summary>
 ${table(['数据集','探针',...headings.map(x=>x+' %'),'领先点数','胜 / 平 / 负'],items)}
 ${meta('导出包括当前方案的配对成绩、controlled 的自适应读出。任务恢复率的详细分母可在末尾选项卡导出。')}</details></section>`;
 out=[out[0]];
 function append(d,base,whole,label){
  for(const [k,raw] of Object.entries({total:whole,...base})){
   for(const [s,v] of Object.entries(raw))out.push([tabs[5],datasets[d]+' · '+label,k==='total'?'综合成绩':info(k),s,...v,delta(v),+(delta(v)>E),+(Math.abs(delta(v))<=E)]);
  }
 }
 if(regular){for (const h of groups)for(const d of domainOrder){let p=inScope(d,h);append(d,p.base,p.whole,timeLabels[h]+' · 第 3000 步')}}
 else for(const r of rows)append(r.d,r.base,r.whole,period);
 append('controlled',plus.tasks,plus.full,'自适应读出 · 第 3000 步 · 等待 100 步');
 return page
}

