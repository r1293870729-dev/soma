"""Display only. Uses the registered report tables and post-run diagnostics."""
from diagnostics import csv_rows
from audit_selected import R,load,policies,p,fmean
from html import escape
from base64 import b64encode

css="""
html{scroll-padding-top:12px}nav{display:flex;flex-wrap:wrap;gap:6px 13px;margin:10px 0 20px}nav a{padding:7px 12px;border-radius:8px;background:#dcebe9;color:#135950;font-size:14px;font-weight:600;margin:0}
a:hover{text-decoration:underline}
figure{margin:16px 0 5px}figure a{display:block;margin:0}img{display:block;max-width:100%;width:100%;height:auto}figcaption{font-size:13px;color:#506578;padding:4px 0}
h3{font-size:17px;margin:18px 0 6px}.formula{color:#113d52;background:#edf4f6;padding:12px 16px;font-size:16px;font-weight:bold;border-radius:8px}details>div{margin-top:10px}
.controls{display:flex;gap:14px;flex-wrap:wrap;margin:12px 0}select{font:inherit;padding:6px 12px;border:1px solid #9fb8bd;color:#15364a;background:white;border-radius:7px;margin-left:5px}
[hidden]{display:none!important}.small a{display:inline-block}.scroll th{font-size:14px}.stats b{color:#11685e}
@media(max-width:680px){.tiles div{flex-basis:125px}.tiles b{font-size:17px}.controls{gap:8px}figcaption{font-size:12px}.scroll{font-size:13px}}
@media print{nav,select,.controls{display:none}table,figure{break-inside:avoid}section{border:0}body{background:white}}
"""
def picture(stem,description):
    data=b64encode((R/(stem+'.png')).read_bytes()).decode()
    return f'<figure><a href="{stem}.png"><img src="data:image/png;base64,{data}" alt="{escape(description)}"></a><figcaption>{escape(description)}　<a href="{stem}.png">PNG 原图</a><a href="{stem}.svg">矢量图</a></figcaption></figure>'

def start():
    v=load(R/'verification.json')
    assert v['verified_paths']==v['rows']==450
    return f"""<nav><a href="#fixed">固定两次</a><a href="#natural">无兜底</a><a href="#alarm">切换和报警</a><a href="#accept">惩罚与验收</a><a href="#details">分任务与种子</a><a href="#params">参数与数据</a></nav>
    <section><div class="accent">已完成　·　每组 75 套三方配对　·　450 / 450 条训练和评分通过核验</div>
    <h2>开发期的领先没有在四个数据集上重现</h2>
    <p>先用 3 个种子选规则，再用 12 个新种子检验。固定两次扩维时，EMA-R 的平均分在开发期领先 4 项，复核只保留 CIFAR 一项。取消兜底并按实际申请数配对后，领先从 3 项变为 0 项。</p>
    {picture('ema_replication','右边两个数字是 EMA-R 超过更强对照的百分点。负数代表落后，两个面板的横轴范围不同。')}
    <p class="small">均值来自第 3000 步的线性探针平衡准确率 BA。每一类分别计算召回率，先平均类别，再平均该数据集的任务，最后平均种子。controlled 在种子内平均两种生成器。450 是轨迹数，每个数据集复核的配对样本数为 12。绿色表格单元只标样本最高均值。</p></section>"""

def where():
    rows=csv_rows('switch_response')
    summary=load(R/'selected.json')['summary']
    tr=''
    for r in rows:
        if r['mode']!='natural' or r['split']!='check':continue
        ds=r['dataset']; n=r['trajectories']
        q=next(x for x in summary if x['dataset']==ds and x['mode']=='natural'and x['split']=='check' and x['arm']=='ema_R')
        name=dict(controlled='controlled',cifar='CIFAR / CIFAR-C',dsprites='dSprites',shapes3d='Shapes3D')[ds]
        tr+=f'<tr><td>{name}</td><td>{r["first_switch"]}/{n}</td><td>{r["second_switch"]}/{n}</td><td>{float(r["median_lag"]):g} 步</td><td>{r["unmatched"]}</td><td>{q["requests"]}</td><td>{q["accepted"]}</td></tr>'
    return f"""<section id="alarm"><div class="accent">04　无兜底组 · 12 个新种子 · 事后诊断</div><h2>发现切换、申请编辑、最终接受是三件事</h2>
    <p>下面只用真实切换时间做事后核对，统计切换后 0 到 100 步内至少确认一次上升的次数。延迟只统计命中的切换。模型在确认后等待 100 步才发起申请。</p>
    <div class="scroll"><table><tr><th>数据集</th><th>第一次命中</th><th>第二次命中</th><th>确认延迟中位数</th><th>未匹配报警</th><th>申请</th><th>接受</th></tr>{tr}</table></div>
    <p class="small">窗口外报警只表示未匹配这两个切换，不能换算成稳定期误报率。窗口内命中也不代表预警了未来任务退化。</p>
    <h3>为什么 CIFAR 第一次切换没有自动扩维？</h3>
    <p>从清晰图到运动模糊，12 个种子的平均 R 都下降了。从切换开始的 100 步中，上升分数最高仅为 −0.736，低于正门槛 6.962。第二次从运动模糊到霜冻，每个种子都上升并报警。固定组在第 1650 步补上第一次扩维，无兜底组只有第二次扩维机会。</p>
    {picture('cifar_signal_direction','CIFAR 的真实逐步读数与每 10 步计算的上升分数。上下两排代表不同的量。')}
    <p><b>dSprites</b> 命中所有切换，固定组 EMA-R 仍落后定期 0.235 个百分点。在两套规则里，EMA-R 都在相同步数申请，强制保留和通过验收才保留的平均差只有 0.032 个百分点。</p>
    <p><b>Shapes3D</b> 的无兜底组在 24 个切换中命中 22 个，另有 3 次报警落在窗口外。开发期领先 4.291 个百分点，复核落后 0.488 个百分点，开发期优势受种子组合影响较大。</p></section>"""

def gate():
    q=next(r for r in csv_rows('events') if r['mode']=='natural'and r['family']=='product_fourier' and r['seed']=='26301'and r['arm']=='ema_R'and r['index']=='1')
    assert int(q['accepted'])==0 and float(q['gain'])<0
    return f"""<section id="accept"><div class="accent">05　受控生成数据 · 相同时刻对照</div><h2>哪一步挡住了扩维？</h2>
    <p><b>两组实际扣除的 P3 复杂度罚分都为 0。</b> 固定组直接保留两次扩维。无兜底组额外容差 δ 和复杂度乘数 λ 都取 0，扩维后的目标要严格低于扩维前和同样预热的不扩维分支才接受。拒绝后保留预热过的原结构。</p>
    <div class="formula">G = min(J<sub>编辑前</sub>, J<sub>不扩维，预热后</sub>) − J<sub>扩维，预热后</sub>　　验收要求 G &gt; 0</div>
    <p>在 controlled 的 24 条 EMA-R 配对轨迹中，两组的 48 个检查时刻完全相同。无兜底组接受 15 次。其余 33 次中，预热过的不扩维分支均给出了更难超过的基准。两组从第一次拒绝起可走向不同模型。</p>
    {picture('controlled_acceptance','同为 EMA-R，强制保留两次扩维相对按收益验收的末步 BA 差。左图按种子，右图按任务。')}
    <p>固定组平均高 1.409 个百分点，12 个种子的原始差值均为正，其中种子 26309 仅高 0.00019 个百分点。S2 和 S3 的新角度 φ 分别高 2.54 和 3.45 个百分点。这里比较的是保留规则，无法据此对三种触发方式排名。</p>
    <h3>一次真实拒绝　·　乘积傅里叶生成器　·　种子 26301</h3>
    <p>第 {p["layouts"]["26301"][0]} 步切换。EMA-R 在第 {q['signal']} 步确认上升，第 {q['t']} 步申请。两条分支从同一快照各预热 20 步，用另一批 512 个样本验收。</p>
    <div class="tiles stats"><div>编辑前 J<b>{float(q["Jpre"]):.6f}</b></div><div>预热不扩维 J<b>{float(q["Jnull"]):.6f}</b></div><div>预热扩维 J<b>{float(q["Jgrow"]):.6f}</b></div><div>收益 G<b>{float(q["gain"]):+.6f}</b></div></div>
    <p>高斯负对数似然含常数，取负值是正常的，越小越好。扩维确实改善了原模型，但不扩维再训练 20 步的成绩略好。本次拒绝。第 2250 步再次拒绝。这条轨迹最终 BA 为 79.04%，相同检查时刻强制扩维两次为 85.85%。单条轨迹无法分离两次编辑的各自贡献。</p>
    <details><summary>查看本轮单节点 P3 公式与参数依据</summary>
    <p>单节点、无边，每次只增加一个共享维度。当前共享宽度为 d，解码器首个投影的输出宽度为 h，历史参考规模为 2048。图保持不变，描述长度增量来自宽度，容量上界增量为 3h+2。</p>
    <div class="formula">C = λ / 2048 × [ln((d+2)/(d+1)) + (3h+2) ln(2048) / 2]　　G &gt; C + δ</div>
    <p>本轮 λ=0，δ=0。2048 是历史参考常数，验收实际用了 512 行。没有比较非零惩罚的弱强，也不能用本实验评价拆分、合并或增删边。单纯增加非负罚分只会让同一时刻的验收更严格。</p></details></section>"""

def drilldown():
    import json
    data={k:csv_rows(k)for k in ('paired','task_results','events','trajectories')}
    for r in data['trajectories']:
        for key in list(r):
            if key not in ('mode','split','dataset','family','seed','arm','accepted','dim','BA','all_extra','MSE','requests'):del r[key]
    html="""<section id="details"><div class="accent">06　逐项核对</div><h2>选择数据集，看每项探针与每次编辑</h2>
    <div class="controls">
    <label>数据集<select id="ds"><option value="controlled">controlled</option><option value="cifar">CIFAR / CIFAR-C</option><option value="dsprites">dSprites</option><option value="shapes3d">Shapes3D</option></select></label>
    <label>方案<select id="mode"><option value="natural">无兜底</option><option value="fixed">固定两次</option></select></label>
    <label>种子组<select id="split"><option value="check">12 个复核种子</option><option value="dev">3 个开发种子</option></select></label></div>
    <noscript>浏览器未开启脚本。可在页尾下载逐种子、每次编辑与任务成绩。</noscript>
    <p class="small">探针输入是编码器的共享和私有后验均值。表中 S1、S2、S3 表示任务所属的数据阶段。所有表格的成绩均在第 3000 步评估。</p>
    <div id="taskView"></div>
    <details><summary>逐种子比较三种触发方式</summary><div id="seedView"></div></details>
    <div class="controls"><label>查看单条记录<select id="seed"></select></label></div>
    <div id="runView"></div>
    <details open><summary>报警、检查和最终保留情况</summary><div id="eventView"></div>
    <p class="small">横线表示无信号确认。G 使用未四舍五入的值判定。固定组只记录 G，不按 G 拒绝。无兜底组拒绝后保留已经预热过的原结构。</p></details></section>
    <script id="data" type="application/json">DATASET_HERE</script>
    <script>
    const el=id=>document.getElementById(id);
    const info=JSON.parse(el('data').textContent);
    const names={theta:'角度 θ',phi:'新角度 φ',branch:'局部分支',class:'类别',x:'横坐标',y:'纵坐标',scale:'尺度',shape:'形状',orientation:'朝向',floor_hue:'地面色调',wall_hue:'墙面色调',object_hue:'物体色调'};
    const arms={ema_R:'EMA-R',periodic:'定期',random:'随机'};
    const families={product_fourier:'乘积傅里叶',mixed_harmonics:'混合谐波',dsprites:'dSprites',cifar:'CIFAR',shapes3d:'Shapes3D'};
    const reason={rise:'上升',periodic:'定期',random:'随机',deadline:'截止兜底'};
    const fmt=x=>Number(x).toFixed(3)+'%';
    const gap=x=>(x>0?'+':'')+x.toFixed(3);
    function block(parent,cols,rv){
      const head=cols.map(c=>'<th>'+c+'</th>').join('');
      const body=rv.map(row=>'<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('');
      el(parent).innerHTML='<div class="scroll"><table><thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody></table></div>';
    }
    const match=r=>r.mode===el('mode').value&&r.split===el('split').value&&r.dataset===el('ds').value;
    function updateSeed(){
      const same=r=>match(r)&&r.seed===el('seed').value;
      block('runView',['来源','方式','BA','MSE','申请','接受','末维','额外更新'],info.trajectories.filter(same).map(r=>[families[r.family],arms[r.arm],fmt(r.BA),Number(r.MSE).toFixed(6),r.requests,r.accepted,r.dim,r.all_extra]));
      block('eventView',['来源','方式','原因','确认步','检查步','收益 G','扩维'],info.events.filter(same).map(r=>[families[r.family],arms[r.arm],reason[r.reason]||r.reason,r.signal||'—',r.t,Number(r.gain).toFixed(7),r.accepted==='1'?'保留':'拒绝']));
    }
    function update(){
      const paired=info.paired.filter(match);
      const prior=el('seed').value;
      el('seed').innerHTML=paired.map(r=>'<option value="'+r.seed+'">'+r.seed+'</option>').join('');
      el('seed').value=paired.some(r=>r.seed===prior)?prior:paired[0].seed;
      const scores=r=>[fmt(r.ema_R),fmt(r.periodic),fmt(r.random),gap(r.ema_R-r.periodic),gap(r.ema_R-r.random)];
      const cols=['EMA-R','定期','随机','减定期 / 点','减随机 / 点'];
      block('taskView',['末步任务',...cols],info.task_results.filter(match).map(r=>[r.task.slice(0,2)+' '+names[r.task.slice(3)],...scores(r)]));
      block('seedView',['种子',...cols],paired.map(r=>[r.seed,...scores(r)]));updateSeed();
    }
    for (const id of ['ds','mode','split'])el(id).addEventListener('change',update);
    el('seed').addEventListener('change',updateSeed);
    update();
    </script>"""
    return html.replace('DATASET_HERE',json.dumps(data,separators=(',',':'),ensure_ascii=False).replace('<',r'\u003c'))
