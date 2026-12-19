"use strict"
const $=x=>document.getElementById(x), live=$('live'), obj=JSON.parse($('payload').textContent), prev=obj.prior, methods=['ema_R','periodic','random'], labels=['EMA-R','定期','随机'], cn=['e','p','r'], names={controlled:'controlled',cifar:'CIFAR / CIFAR-C',dsprites:'dSprites',shapes3d:'Shapes3D',all:'数据集等权'}, factor={theta:'角度 θ',phi:'因子 φ',branch:'局部分支',class:'分类',x:'横坐标',y:'纵坐标',floor_hue:'地板颜色',wall_hue:'墙面颜色',object_hue:'物体颜色',scale:'尺度',orientation:'朝向',shape:'形状'}
const fmt=(x,n=2)=>x==null?'—':Number(x).toFixed(n),pct=x=>fmt(x)+'%', point=x=>'<span class="'+(+x>0?'good':'down')+'">'+(+x>0?'+':'')+fmt(x,Math.abs(x)<0.005?6:3)+'</span>', frac=(x,n)=>x+' / '+n
function task(x){const k=x.slice(3);return x.slice(0,2)+' · '+(k=='class'?['干净图像分类','运动模糊分类','霜冻分类'][+x[1]-1]:factor[k]||k)}
function table(cols,rows){return '<div class="scroll"><table><thead><tr>'+cols.map(x=>'<th scope="col">'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr><th scope="row">'+row[0]+'</th>'+row.slice(1).map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'}
const options=(id,list)=>{$(id).innerHTML=list.map(t=>'<option value="'+t[0]+'">'+t[1]+'</option>').join('')}
const bars=(title,data)=>'<div><h3>'+title+'</h3>'+methods.map((a,j)=>'<div class="barline"><b class="'+cn[j]+'">'+labels[j]+'</b><div class="track"><div class="'+cn[j]+'" style="width:'+Number(data[a])+'%"></div></div><span>'+pct(data[a])+'</span></div>').join('')+'</div>'
function fill(){
 const sample=$('batch').value,d=$('source').value,same=v=>v.dataset===d&&v.sample===sample
 const t=prev.timing.find(same),b=prev.ba.find(r=>same(r)&&r.unit==='dataset_seed')
 $('previous').innerHTML='<div class="pair">'+bars('平均等待占比 ↓',t)+bars('末步多任务 BA ↑',b)+'</div>'+table(['评价','EMA-R','定期','随机'],[['有申请的阶段',...methods.map(k=>frac(t[k+'_covered'],t.transitions))],['相同条件内 BA 严格第一',...['first','first_periodic','first_random'].map(k=>frac(b[k],b.n))]])+'<div class="line">本批 '+t.n+' 组中，EMA-R 有 '+t.earliest+' 组平均等待最短，'+b.first+' 组末步 BA 最高，两项都领先的有 '+t.fast_and_BA+' 组。</div><p class="foot">每个数据集与种子组成一组。各生成器的切换次数逐次统计，controlled 含两种生成器。严格第一要求同时胜过其余两个对照。</p>'
 const rs=prev.tasks.filter(r=>r.sample==sample&&(d==='all'||r.dataset===d))
 $('oldall').innerHTML='<p>以下内容与上方选择联动。“种子内第一”按同一种子下直接比较三种方法得到。</p>'+table(['数据集','任务',...labels,'对较强均值 / 点','种子内第一'],rs.map(v=>[names[v.dataset],task(v.task),...methods.map(k=>pct(v[k])),point(v.vs_better),frac(v.first,v.n)]))
}
function changeBatch(){const b=$('batch').value;options('source',(b==='fresh'?['controlled']:['all','controlled','cifar','dsprites','shapes3d']).map(d=>[d,names[d]]));fill()}
$('source').onchange=fill;$('batch').onchange=changeBatch;changeBatch()
$('same').innerHTML=table(['数据集','任务','开发组 / 点','旧 12 种子 / 点','旧种子内第一'],prev.same.filter(v=>+v.both).map(v=>{const z=prev.tasks.find(q=>q.dataset===v.dataset&&q.task===v.task&&q.sample==='used');return [names[v.dataset],task(v.task),point(v.dev),point(v.used),frac(z.first,z.n)]}))
const runs=obj.newer
if(!runs||!runs.complete){live.innerHTML='<p class="line">已登记恢复方案。当前有 '+(runs?.n||0)+' / '+obj.total+' 组通过重放与探针校验。未形成的结果不作估计。</p>'}

