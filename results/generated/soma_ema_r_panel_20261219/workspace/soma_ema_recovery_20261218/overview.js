if(runs && runs.complete) {
 (function(){
 const data=runs, z=$('reporthome'), ordered=['all',...data.ds]
 const cls=(i,l)=>'<span class="'+cn[i]+'">'+l+'</span>'
 const xstr=(x,n)=>fmt(x,n)
 z.hidden=false
 z.innerHTML='<div class="mini">四数据集 · 12 个旧种子 · 48 组三方配对已完成</div>'+
 '<h2>切换后 500 步，EMA-R 的旧任务平均缺口最小</h2>'+
 '<p>先对照同一个模型切换前的成绩，逐项统计旧任务掉了几分，再把持续时间计入平均。掉得越少，或回升得越快，这个数都会越小。</p>'+
 '<div class="row" id="windowSwitch"><button value="0" aria-pressed="true">两次切换等权</button><button value="2" aria-pressed="false">S1 → S2</button><button value="3" aria-pressed="false">S2 → S3</button></div>'+
 '<div class="legend">'+labels.map((x,i)=>cls(i,'<i></i>'+x)).join('')+' <span class="foot">旧任务平均缺口，单位为百分点 · 短条较好</span></div>'+
 '<div id="overviewplot"></div><p class="foot">各行共用同一刻度。四个数据集等权，controlled 先在种子内平均两种生成器。点击数据集可看单次切换曲线。选择两次等权时，点击后先显示第二次切换。</p><div id="stageInsight" class="line"></div>'+
 '<div class="pair"><div><h3>优势出现在哪里？</h3><p>按数据集均值，EMA-R 在 3/4 个数据集的缺口最小。逐个比较 48 组，EMA-R 有 <b>28 组</b>胜定期、<b>25 组</b>胜随机，其中 <b>17 组</b>同时胜两者。</p><p>四数据集等权后，按种子成组重抽，EMA-R 比定期少损失 <b>0.144 点</b>，描述性 95% 区间为 [0.021, 0.269]。比随机少损失 <b>0.215 点</b>，区间为 [−0.011, 0.435]，仍包含零。</p></div>'+
 '<div><h3>能说“恢复更快”吗？</h3><p>还不能。按连续两次超过 2 点的判定，120 次切换中有 13 次三组都持续下降，其中只有 2 次三组都在 500 步内恢复。各组单独看，已恢复样本的恢复时刻中位数均为第 300 步。</p><p>全程每组各申请 109 次。切换后 500 步内，每窗平均追加训练量依次为 34.58、29.58 和 13.33 步，时机和额外训练量都会影响短期结果。</p></div></div>'+
 '<details><summary>只用一句话汇报，以及要避免的推断</summary><p>在四数据集的旧种子配对回放中，EMA-R 较早发起检查，切换后 500 步的旧任务时间平均缺口较小，尤其是第二次切换。尚不能将这种差异直接归因于当次编辑，或断言发生下降后恢复更快。</p><p>四组数据集等权时，切换前 EMA-R、定期、随机的旧任务 BA 为 60.64%、60.75%、60.97%，切换后平均为 61.00%、60.90%、60.99%。单项进步不会抵消其他任务的下降。全部已到达任务的 1–500 步平均 BA 为 56.30%、56.17%、56.35%，三者接近。</p><p>开发期已经使用过这些数据，全程申请数由 EMA-R 跑完后决定。后续若要识别当次编辑的因果效果，应从同一份切换前快照分叉，在同一批数据、相同预热预算下比较不同申请时机并加入不扩维对照。</p></details>'
 const vals=(d,j,a)=>{
  if(!j)return data.summary.find(s=>s.dataset===d&&s.method===a).deficit
  const v=data.stages.filter(s=>s.method===a&&s.stage===j&&(s.dataset===d||d==='all'))
  return v.reduce((s,x)=>s+x.deficit,0)/v.length
 }
 const high=Math.ceil(Math.max(...data.stages.map(v=>v.deficit))*2)/2
 function switchStage(j){
  document.querySelectorAll('#windowSwitch button').forEach(b=>b.setAttribute('aria-pressed',String(+b.value===j)))
  $('overviewplot').innerHTML=ordered.map(d=>{
   const v=methods.map(a=>vals(d,j,a)), win=Math.min(...v)
   return '<div class="microset">'+(d==='all'?'<b>四数据集等权</b>':'<a data-d="'+d+'" href="#trace">'+names[d]+'</a>')+'<div>'+v.map((x,i)=>'<div class="microline"><span class="'+cn[i]+' sr">'+labels[i]+'</span><div class="track"><div class="'+cn[i]+'" style="width:'+x/high*100+'%"></div></div><span class="'+(x===win?'focusrow':'')+'">'+xstr(x,3)+'</span></div>').join('')+'</div></div>'
  }).join('')
  $('overviewplot').querySelectorAll('[data-d]').forEach(el=>el.onclick=()=>{
   $('cd').value=el.dataset.d;$('cj').value=String(j||3);$('cs').value='all';$('cf').value='all';$('cy').value='gap'
   for(let i=0;i<3;i++)$('vis'+i).checked=true
   $('cd').onchange()
  })
  $('stageInsight').innerHTML=({0:'两次切换合计，平均缺口依次为 <b>0.772、0.916、0.986 点</b>。差距主要在第二次切换，CIFAR 和 Shapes3D 的差别较大。',2:'第一次切换，随机的平均缺口最低，EMA-R 次之。CIFAR 的定期与 EMA-R 在这个窗口内都没有申请，旧任务曲线重合。',3:'第二次切换，EMA-R 的平均缺口较定期少 <b>0.263 点</b>，较随机少 <b>0.446 点</b>。Shapes3D 的新阶段朝向探针在此窗口平均 BA 也较高，三组分别为 21.82%、17.25%、19.40%。该细分结果用于解释整体差异。'})[j]
 }
 document.querySelectorAll('#windowSwitch button').forEach(b=>b.onclick=()=>switchStage(+b.value))
 switchStage(0)
 })()
}

