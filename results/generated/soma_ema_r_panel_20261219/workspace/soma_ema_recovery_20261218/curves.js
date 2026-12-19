if(runs && runs.n) {
(function(){
const run=runs, ds=run.ds.filter(d=>run.summary.some(x=>x.dataset===d)), all=run.complete?['all',...ds]:ds
const col=(i,txt)=>'<span class="'+cn[i]+'">'+txt+'</span>',title=labels.map((l,i)=>col(i,l))
const get=(src,dataset,key)=>methods.map(m=>src.find(x=>x.dataset===dataset&&x.method===m)[key])
const avg=xs=>xs.length?xs.reduce((a,b)=>a+b,0)/xs.length:null
const rows=(d)=>run.pairs.filter(x=>d==='all'||x.dataset===d)
const count=(arr,p)=>arr.filter(p).length
const pn=(x,n=3)=> (x>0?'+':'')+fmt(x,n)
const block=(txt,unit=3)=>table(['数据集',...title,'对定期 / 点','对随机 / 点'],all.map(d=>{
 const v=get(run.summary,d,txt), sign=txt==='deficit'?-1:1
 return [names[d],...v.map(y=>fmt(y,unit)+(sign<0?'':'%')),point(sign*(v[0]-v[1])),point(sign*(v[0]-v[2]))]
}))
const head=(run.complete?'全部通过':'当前已配对')+'　'+run.n+' / '+obj.total+' 组　·　'+run.models+' 条模型轨迹　·　'+run.observations.toLocaleString()+' 个观测位置　·　'+run.measurements.toLocaleString()+' 项探针评分'
const msg=run.complete?'每组均核过 3000 步训练日志、编辑决定和末步模型哈希。':'重放完成 '+run.counts.raw+' / '+run.counts.total+' 个来源与种子组合，探针完成 '+run.counts.scored+' 个。当前仅作过程监测，请刷新查看进度。'
let html='<p class="lead">'+head+'</p><p class="foot">'+msg+' 重复快照共用评分，观测位置包含三组共有的模型。更新于 '+run.time+'。</p>'
if(run.complete){
 const v=get(run.summary,'all','deficit'), w=count(run.pairs,x=>x.first), t=count(run.pairs,x=>x.tied)
 html+='<div class="headcards">'+labels.map((l,i)=>'<div>'+col(i,l)+' · 旧任务平均缺口<b>'+fmt(v[i],3)+' 点</b>越低越好</div>').join('')+'</div>'
 const ps=prev.pairs.filter(x=>x.sample==='used'&&+x.earliest)
 const both=ps.filter(x=>run.pairs.some(y=>+x.seed===y.seed&&x.dataset===y.dataset&&y.first)).length
 html+='<div class="line">在 '+run.n+' 组中，EMA-R 的平均缺口有 <b>'+w+' 组</b>严格最小，另有 '+t+' 组并列最小。以往申请较快的 '+ps.length+' 组中，有 <b>'+both+' 组</b>也取得最小缺口。申请时机与任务表现是不同的评价。</div>'
}
html+='<h3>旧任务在 500 步内平均损失了多少分？</h3><p>主指标为切换后的平均缺口，单位是百分点。末两列用对照减去 EMA-R，正值代表 EMA-R 少损失了分数。各组均以自己的切换前成绩为基准。这里所称的“点”都是 BA 的百分点。</p>'+block('deficit')+
 '<details><summary>逐数据集检查严格胜出的组数和起点</summary>'+table(['数据集','完整组','胜定期','胜随机','同时胜两组','并列最小'],all.map(d=>{
 const ar=rows(d)
 return [names[d],ar.length,count(ar,x=>x.adv_periodic>1e-9),count(ar,x=>x.adv_random>1e-9),count(ar,x=>x.first),count(ar,x=>x.tied)]
 }))+'<h3>各组切换前的旧任务 BA</h3>'+block('base',2)+'<p>在 BA 表中，末两列改用 EMA-R 减对照。各表的差值为正表示 EMA-R 占优。差值按未四舍五入的数据计算。</p></details>'
html+='<h3>旧任务、新阶段和所有已到达任务，分别学到了什么程度？</h3><p>下表报告各时间段的平均 BA，越高越好。末两列用 EMA-R 减去对照。任务标签只供离线训练、选择和评价探针。每次冻结当时的表征，重新拟合线性分类器。</p><div class="row"><label><span>查看任务</span><select id="level"><option value="old_auc">旧任务 · 0 至 500 步</option><option value="new_auc">新阶段 · 1 至 500 步</option><option value="seen_auc">全部已到达 · 1 至 500 步</option><option value="old500">旧任务 · 第 500 步</option><option value="new500">新阶段 · 第 500 步</option><option value="seen500">全部已到达 · 第 500 步</option></select></label></div><div id="levelout"></div>'
if(run.complete){
 const desc={deficit:'少损失的分数',old_auc:'旧任务平均 BA',new_auc:'新阶段平均 BA',seen_auc:'全部已到达平均 BA'}
 html+='<details><summary>四个数据集等权的配对差异与不确定性</summary>'+table(['看哪项','对照','EMA-R 优势 / 点','描述性 95% 区间','获胜种子'],run.ci.map(x=>[desc[x.metric],labels[methods.indexOf(x.vs)],point(x.mean_adv),'['+pn(x.lo)+', '+pn(x.hi)+']',frac(x.wins,x.n)]))+
 '<p>同一数据集和种子先平均两次切换，controlled 再平均两种生成器。四个数据集等权，在同一训练种子下比较三组。用 12 个种子编号整组有放回抽样 10,000 次，取均值差的 2.5% 和 97.5% 分位数。相同种子只抽一次编号，四个数据集与三种触发一起保留。区间若横跨零，差异方向仍不确定。各项为探索性描述，未校正多重比较。</p></details>'
}
html+='<h3 id="trace">切换前后的实测曲线</h3><p>选中一个数据集，选择切换、种子或具体探针。横轴为从新阶段开始计的主训练步数。0 是切换前最后一步。单击图表或使用左右方向键查看测量点。</p>'+
 '<div class="row"><label><span>数据集</span><select id="cd"></select></label><label><span>切换</span><select id="cj"><option value="2">S1 → S2</option><option value="3">S2 → S3</option></select></label><label id="family"><span>生成器</span><select id="cf"></select></label><label><span>种子</span><select id="cs"></select></label></div>'+
 '<div class="row sub"><label><span>纵轴</span><select id="cy"></select></label><span id="units" class="foot"></span></div>'+
 '<div class="legend choices">'+labels.map((l,i)=>'<label class="'+cn[i]+'"><input type="checkbox" checked id="vis'+i+'"><i></i>'+l+'</label>').join('')+'</div>'+
 '<div id="guideNote"></div><div id="graph"  class="panelchart" tabindex="0" role="group" aria-label="三种触发下的实测曲线，可按左右方向键读数"></div><div class="tip" id="cursor" aria-live="polite"></div><div id="eventLegend" class="foot"></div><p id="note" class="foot"></p><details><summary>逐点读数与实际申请位置</summary><div id="dataGrid"></div></details>'+
 '<details><summary>分开查看两次切换，以及观察窗内的追加计算</summary><p>各列均为对应阶段内的均值。每次申请要训练两个分支，各 20 步，其中一个分支投入后续训练。500 步内申请次数不同会造成额外更新数不同。</p><div id="stageGrid"></div></details>'
html+='<h3>发生持续下降后，有多少次真正恢复？</h3><div class="row"><label><span>数据集</span><select id="sd"></select></label><label><span>恢复容差</span><select id="threshold"><option value="2">2 点 · 预设</option><option value="1">1 点 · 较严</option><option value="5">5 点 · 较宽</option></select></label></div><div id="stateGrid"></div>'+
 '<p>这里的单位是一次切换。全批次中 controlled 有两个生成器，共有 48 次切换，其余每个数据集各有 24 次。汇总计数中 controlled 占两份，主指标均值对数据集等权。连续两次超限才确认下降，之后连续两次回到容差内才算恢复。未下降、恢复、仍未确认恢复互斥。恢复时刻以切换为零点，仅对观察到恢复的样本取中位数。</p>'+
 '<p class="foot">改变容差会影响结论。四数据集合计，若容差为 1 点，三组确认下降分别有 54、49、46 次。容差为 2 点是 18、28、25 次，5 点时仅为 3、5、6 次。不同触发可能让不同轨迹进入“下降”组，不能只凭各自恢复样本的中位数判定速度排名。每隔 50 步才复测，短暂波动可能漏掉，500 步后的恢复也观察不到。</p>'
live.innerHTML=html
$('level').onchange=()=>{$('levelout').innerHTML=block($('level').value,2)}
$('level').onchange()
const setup=()=>{const sel=run.complete?['all',...ds]:ds
 options('sd',sel.map(d=>[d,d==='all'?'全部 · 按切换计数':names[d]]))
 options('cd',ds.map(d=>[d,names[d]]))}
setup()
function showState(){
 const d=$('sd').value,h=+$('threshold').value
 const select=x=>(x.dataset===d||d==='all')&&x.threshold===h
 const st=methods.map(a=>run.stats.find(x=>x.dataset===d&&x.method===a&&x.threshold===h))
 const cm=run.common.filter(select),match=cm.filter(x=>x.all_drop),same=cm.filter(x=>x.all_recovered)
 let out=table(['触发','总切换','未确认下降','确认下降','已恢复','到 500 步未恢复','仅已恢复的中位步'],st.map((x,i)=>[title[i],x.N,x.no_drop,x.N-x.no_drop,x.recovered,x.censored,fmt(x.median_rec,0)]))
 out+='<div class="line">同一个来源、种子和切换下，三种方法都确认下降的有 <b>'+match.length+' / '+cm.length+'</b> 次。其中三种方法都在 500 步内确认恢复的有 <b>'+same.length+'</b> 次。'+(match.length?'在共同下降的切换中，'+methods.map((a,i)=>labels[i]+' 恢复 '+count(match,x=>x[a]!=null)+' 次').join('，')+'。':'缺少共同下降的情形，无法比较配对恢复时间。')+'</div>'
 if(same.length)out+=table(['三组都恢复的同一批切换',...title],[['从切换到确认恢复的平均步数',...methods.map(a=>fmt(avg(same.map(r=>r[a])),1))],['从确认下降到确认恢复的平均步数',...methods.map(a=>fmt(avg(same.map(r=>r[a+'_lag'])),1))]])+'<p class="foot">这张小表仅作补充。它按结果筛选了都能恢复的切换。</p>'
 $('stateGrid').innerHTML=out
}
$('sd').onchange=$('threshold').onchange=showState
showState()
const stages={2:'S1 → S2',3:'S2 → S3'}
const grid=run.grid
const selectV=(x)=>x.ds===$('cd').value&&x.j===+$('cj').value&&($('cf').value==='all'||x.f===$('cf').value)&&($('cs').value==='all'||x.s===+$('cs').value)
function changeData(){
 const d=$('cd').value, f=$('cf').value,s=$('cs').value
 const ctl=d==='controlled'
 $('family').style.display=ctl?'flex':'none'
 options('cf',ctl?[['all','两种等权'],['product_fourier','product_fourier'],['mixed_harmonics','mixed_harmonics']]:[['all',names[d]]])
 if(ctl&&f)$('cf').value=f
 const avail=rows(d).map(x=>x.seed).sort((a,b)=>a-b)
 options('cs',[['all',avail.length+' 个配对种子均值'],...avail.map(x=>[x,x])])
 if(avail.includes(+s))$('cs').value=s
 const z=run.stages.filter(x=>x.dataset===d).sort((a,b)=>a.stage-b.stage||methods.indexOf(a.method)-methods.indexOf(b.method))
 $('stageGrid').innerHTML='<p>当前数据集为 '+names[d]+'，两次切换分列，包含全部完成种子和生成器。</p>'+table(['切换','触发','缺口 / 点 ↓','旧任务 BA','新阶段 BA','全部 BA','申请','保留','额外更新'],z.map(x=>[stages[x.stage],title[methods.indexOf(x.method)],fmt(x.deficit,3),pct(x.old_auc),pct(x.new_auc),pct(x.seen_auc),fmt(x.requests),fmt(x.window_keeps),fmt(x.window_updates,1)]))
 changeTransition()
}
function changeTransition(){
 const d=$('cd').value, j=+$('cj').value,last=$('cy').value
 const map=new Map()
 run.task.filter(x=>x[0]===d&&x[3]===j).forEach(x=>map.set(x[5],x[6]))
 const list=[['gap','旧任务缺口 ↓'],['old','旧任务 BA ↑'],['new','新阶段 BA ↑'],['seen','所有已到达任务 BA ↑'],['updates','累计额外更新']]
 for(const [k,r] of map)list.push([k,(r==='old'?'旧 · ':'新阶段 · ')+task(k)+' BA'])
 options('cy',list)
 if(list.some(x=>x[0]===last))$('cy').value=last
 collect()
}
let events=[],lines=[],units,at=2,span=[0,0],key='gap',valid=[],ids=[]
const vis=i=>$('vis'+i).checked
const readout=v=>v==null?'—':fmt(v,key==='gap'?3:key==='updates'?1:2)+(units==='%'?'%':'')
function collect(){
 const vec=run.vectors.filter(selectV)
 key=$('cy').value
 units=key==='gap'?'百分点':key==='updates'?'步':'%'
 const multi=!Object.hasOwn(vec[0],key)
 const items=multi?run.task.filter(x=>x[5]===key&&selectV({ds:x[0],s:x[1],f:x[2],j:x[3]})):[]
 lines=methods.map(a=>{const arr=multi?items.filter(x=>x[4]===a).map(x=>x[7]):vec.filter(x=>x.a===a).map(x=>x[key])
 return grid.map((k,j)=>avg(arr.map(r=>r[j]).filter(v=>v!=null)))})
 valid=grid.map((x,j)=>j).filter(j=>lines[0][j]!=null)
 ids=vec.filter(x=>x.a===methods[0]).map(x=>x.f+'_'+x.s)
 if(!valid.includes(at))at=valid[0]
 $('units').textContent='单位为'+units+'　·　'+ids.length+' 个来源与种子组合'
 const fixed=ids.length===1, stage=+$('cj').value, tau=fixed?run.edges[ids[0]][stage-2]:null
 const header=['切换后步数',...(fixed?['训练步']:[]),...title]
 let out=table(header,valid.map(j=>[grid[j],...(fixed?[tau-1+grid[j]]:[]),...lines.map(ys=>readout(ys[j]))]))
 let edit=[];events=methods.map(()=>[])
 for(const id of ids){
  const first=run.edges[id][stage-2]
  const acts=run.edits.filter(x=>x.source+'_'+x.seed===id&&x.t>=first&&x.t<first+500)
  for(const e of acts)events[methods.indexOf(e.method)].push({k:e.t-first+1,keep:e.accepted})
  edit.push([id,first,...methods.map(a=>acts.filter(x=>x.method===a).map(x=>'+'+(x.t-first+1)+' 步 · '+(x.accepted?'保留':'拒绝')).join('，')||'无')])
 }
 out+=table(['来源与种子','切换首批',...title],edit)
 $('dataGrid').innerHTML=out
 const why=$('cd').value==='cifar'&&stage===3&&$('cs').value==='all'
 $('guideNote').innerHTML=why?'<div class="line">读图例子　CIFAR 第二次切换的第 50 步，旧任务缺口已经是 1.249、2.439、2.870 点。EMA-R 从第 113 到 121 步才申请，定期组此前已在 S2 申请过。第 50 步的差别来自截至当时的训练历史，不能归因于之后的申请。</div>':''
 $('eventLegend').innerHTML='<p class="foot">图下的竖线标记申请时刻，相同步数会重叠。实线为保留，虚线为拒绝。以下为本窗的申请数与保留数。</p><div class="legend">'+events.map((ls,i)=>col(i,labels[i]+'　'+ls.length+' 次申请 · 保留 '+ls.filter(v=>v.keep).length)).join('')+'</div>'
 
 $('note').textContent=(fixed?'本次切换的首批是训练第 '+tau+' 步。':'按各自的真实切换点对齐，主训练步数因种子而异。')+(key==='gap'?'缺口越小越好。2 点容差落在纵轴内时以虚线显示，恢复判定针对单条轨迹，不能用平均曲线数次数。':key==='updates'?'每次申请两条分支各 20 步，其中一条分支继续训练。均值可以为小数。':'分数越高越好。新阶段任务从第 1 步开始。')+' 圆点为测量位置，线段只帮助读图。0 和 1 步靠得很近，可用方向键或下方表格查看。'
 draw()
}
function showTip(){
 const cur=$('guide')
 if(!cur)return
 let x=span[0]+span[1]*grid[at]/500
 cur.setAttribute('x1',x);cur.setAttribute('x2',x)
 $('cursor').innerHTML='<b>'+(grid[at]===0?'切换前最后一步':'切换后 '+grid[at]+' 步')+'</b>　'+methods.map((a,i)=>vis(i)?col(i,labels[i]+'　'+readout(lines[i][at])):'').filter(Boolean).join('　　 ')
}
function draw(){
 const wrap=$('graph'), W=Math.max(316,wrap.clientWidth),H=W>680?420:368, left=W>680?64:53,right=W-20,top=22,bottom=H-120
 const included=methods.map((a,i)=>i).filter(vis)
 if(!included.length){wrap.innerHTML='<p>请至少勾选一条曲线。</p>';$('cursor').textContent='';return}
 const all=included.flatMap(i=>lines[i]).filter(x=>x!=null), lo=Math.min(...all),hi=Math.max(...all)
 const pad=Math.max((hi-lo)*.12,key==='gap'?.03:key==='updates'?1:.15)
 const y0=Math.max(0,lo-pad),y1=Math.min(units==='%'?100:Infinity,hi+pad),dy=y1-y0
 span=[left,right-left]
 const X=i=>left+grid[i]/500*span[1], Y=v=>bottom-(bottom-top)*(v-y0)/(dy||1)
 let pic='<svg role="img" aria-label="切换后 '+units+' 实测值" viewBox="0 0 '+W+' '+H+'" xmlns="http://www.w3.org/2000/svg">'
 const lin=(x,y,u,v,opt)=>'<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="var(--line)" '+(opt||'')+'/>'
 for(let i=0;i<=5;i++){
  let x=left+span[1]*i/5,v=y0+dy*i/5,y=Y(v)
  pic+=lin(left,y,right,y)+lin(x,top,x,bottom,'opacity=".68"')
  pic+='<text x="'+(left-9)+'" y="'+(y+4)+'" text-anchor="end">'+fmt(v,dy<.1?3:dy<2?2:dy<15?1:0)+'</text><text x="'+x+'" y="'+(bottom+19)+'" text-anchor="middle">'+i*100+'</text>'
 }
 pic+='<text x="'+(left+right)/2+'" y="'+(H-4)+'" text-anchor="middle">切换后的主训练步数</text>'
 if(key==='gap'&&y0<=2&&y1>=2)pic+=lin(left,Y(2),right,Y(2),'style="stroke:var(--muted)" stroke-dasharray="4 4"')
 for(const i of included.slice().reverse()){
 const v=lines[i],color='var(--'+cn[i]+')'
 pic+='<polyline points="'+valid.map(j=>X(j)+','+Y(v[j])).join(' ')+'" stroke="'+color+'" stroke-width="2.45" stroke-linecap="round" stroke-linejoin="round" fill="none"/>'
 for(const j of valid)pic+='<circle cx="'+X(j)+'" cy="'+Y(v[j])+'" r="3.1" fill="'+color+'"/>'
 }
 for(let i=0;i<3;i++){
  const y=bottom+40+i*21
  const color='var(--'+cn[i]+')'
  pic+='<text class="axisband" x="'+(left-6)+'" y="'+(y+4)+'" text-anchor="end" style="fill:'+color+'">'+labels[i]+'</text>'+lin(left,y,right,y)
  if(!vis(i))continue
  for(const ev of events[i]){
   const x=left+(right-left)*ev.k/500
   pic+=lin(x,y-7,x,y+7,'style="stroke:'+color+'" stroke-width="2.2" '+(ev.keep?'':'stroke-dasharray="3 2"'))
  }
  if(!events[i].length)pic+='<text x="'+(left+7)+'" y="'+(y-3)+'" class="axisband">无申请</text>'
 }
 pic+=lin(X(at),top,X(at),bottom+89,'id="guide" style="stroke:var(--fg)" opacity=".6" stroke-dasharray="3 4"')+'</svg>'
 wrap.innerHTML=pic
 showTip()
}
$('graph').onpointermove=$('graph').onpointerdown=e=>{
 const b=$('graph').getBoundingClientRect(),k=((e.clientX-b.left)*Math.max(b.width,316)/b.width-span[0])*500/span[1]
 at=valid.reduce((a,b)=>Math.abs(grid[a]-k)<Math.abs(grid[b]-k)?a:b)
 showTip()
}
$('graph').onkeydown=e=>{if(!['ArrowRight','ArrowLeft'].includes(e.key))return
 e.preventDefault();at=valid[Math.max(0,Math.min(valid.length-1,valid.indexOf(at)+(e.key==='ArrowLeft'?-1:1)))];showTip()}
$('cd').onchange=changeData;$('cj').onchange=changeTransition
$('cf').onchange=$('cs').onchange=$('cy').onchange=collect
for(let i=0;i<3;i++)$('vis'+i).onchange=draw
window.addEventListener('resize',draw)
if(run.complete&&ds.includes('cifar')){$('cd').value='cifar';$('cj').value='3'}
changeData()
let files=[['by_dataset','数据集汇总'],['stage_average','按切换汇总'],['by_seed','配对种子'],['task_scores','全部探针记录'],['measured','各实测位置'],['paired_effects','优势与并列'],['edits','实际申请'],['sensitivity','三档恢复标准'],['states','持续下降与恢复'],['common_recovery','共同下降组']]
if(run.complete)files.push(['seed_intervals','配对区间'])
$('newlinks').innerHTML=files.map(([n,t])=>'<a href="'+n+'.csv">'+t+'</a>').join('')
})()
}

