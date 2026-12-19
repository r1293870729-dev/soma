"""Build the portable, fully offline report from the paired audit inputs."""
from support import enrich
from analyse import R,HERE,arms,samples,datasets,group,m,cmp,read
import sys,html
text={'dev':'开发组 · 3 个种子','used':'旧种子 · 12 个','fresh':'新种子 · 12 个'}
source={'dev':'9001–9003　·　四个数据集　·　已用于参数筛选','used':'26301–26312　·　四个数据集　·　此前已查看，作为诊断','fresh':'48101–48112　·　仅 controlled　·　锁定方案后复核'}
dslabel=dict(controlled='controlled',cifar='CIFAR / CIFAR-C',dsprites='dSprites',shapes3d='Shapes3D',all='等权汇总')
name=dict(ema_R='EMA-R',periodic='定期',random='随机')
factors={'theta':'角度 θ','phi':'新增因子 φ','branch':'局部分支','class':'分类','x':'横坐标','y':'纵坐标','scale':'尺度','orientation':'朝向','shape':'形状','wall_hue':'墙面色相','floor_hue':'地面色相','object_hue':'物体色相'}
def probe(row):
    stage,label=row['task'].split('_',1)
    word=factors[label]
    if label=='class':word={'S1':'干净图像分类','S2':'运动模糊分类','S3':'霜冻分类'}[stage]
    return stage+' · '+word
def fmt(x):
    if abs(x)<1e-9:return '0.000'
    return ('%+.6f'if abs(x)<.005 else '%+.3f')%x
def delta(x):
    return '<span class="'+('up'if x>1e-9 else 'down'if x< -1e-9 else '')+'">'+fmt(x)+'</span>'
def pct(x):return f'{x:.2f}%'
def frac(x,n):return f'{x} / {n}'
def top(v,unit='%',low=False):
    f=min if low else max
    vs=[v[k] for k in arms];a=f(vs)
    return [('<b>'+f'{val:.2f}'+unit+'</b>') if abs(val-a)<1e-9 else f'{val:.2f}'+unit for val in vs]
def tb(headers,rows):
    def line(row):return '<tr><th scope="row">'+str(row[0])+'</th>'+''.join('<td>'+str(value)+'</td>'for value in row[1:])+'</tr>'
    return '<div class="scroll"><table><thead><tr>'+''.join('<th scope="col">'+c+'</th>'for c in headers)+'</tr></thead><tbody>'+''.join(line(r)for r in rows)+'</tbody></table></div>'
def detail(title,body,opened=False):return '<details'+(' open' if opened else '')+'><summary>'+title+'</summary>'+body+'</details>'
def bar(title,n,b,info):
    val=n/b*100
    return f'<div class="barrow"><div><strong>{title}</strong><small>{info}</small></div><div class="meter"><span style="width:{val:.5f}%"></span></div><div class="stat">{n}/{b}　<b>{val:.1f}%</b></div></div>'
def srow(z,s,ds='all',unit='dataset_seed',measure='BA'):
    return next(v for v in z['summary']if v['sample']==s and v['dataset']==ds and v['unit']==unit and v['measure']==measure)
def trow(z,s,d='all'):return next(v for v in z['time']if v['sample']==s and v['dataset']==d)
def per_sample(z,s):
    ds=datasets if s!='fresh'else ['controlled']
    a=srow(z,s);b=srow(z,s,unit='task_mean');c=srow(z,s,unit='task_seed')
    n=3 if s=='dev'else 12
    note={'dev':'在 12 个数据集与种子的组合中，EMA-R 有 9 次严格第一。细分到 66 条单探针记录，严格第一的比例降到 48.5%，另有 2 次并列第一。','used':'在之前看过的 12 个种子上，EMA-R 的多任务均值有 14/48 次严格第一。按四数据集等权合并到种子内，只在 2/12 个种子排第一。','fresh':'在 12 个新种子中，EMA-R 对随机赢 10 次，对定期赢 5 次，只有 4 次同时胜过两者。S3 局部分支辨别有 7 次严格第一。'}[s]
    p='<h2>'+text[s]+'</h2><p>'+source[s]+'</p><div class="callout">'+note+'</div>'
    p+='<h3>怎样定义“一次胜出”会改变答案</h3><div class="bars">'
    p+=bar('数据集 × 种子',a['first'],a['n'],'同一训练条件的全部探针等权')
    p+=bar('阶段探针',b['first'],b['n'],'每项探针先跨种子平均')
    p+=bar('阶段探针 × 种子',c['first'],c['n'],'每项探针在每个种子单独比较')
    p+='</div><p class="muted">中线为 50%。每一行都按未舍入结果计算，EMA-R 必须同时高于两个对照，平局不计。三行是同一批数据的不同汇总，不能累加。</p>'
    p+=tb(['单位','胜定期','胜随机','严格第一','并列第一','总数'],[[t,v['periodic_W'],v['random_W'],v['first'],v['tied_first'],v['n']]for t,v in [('数据集 × 种子',a),('阶段探针',b),('阶段探针 × 种子',c)]])
    p+='<h3>每个数据集的末步多任务 BA</h3>'
    pairs=[]
    for d in ds+(['all']if len(ds)>1 else []):
        r=srow(z,s,d);q=srow(z,s,d,'task_mean')
        pairs.append([dslabel[d],*top(r),delta(r['mean_vs_higher_mean']),frac(r['first'],r['n']),frac(q['first'],q['n'])])
    p+=tb(['数据集','EMA-R','定期','随机','对较强均值 / 点','种子内第一','探针均值第一'],pairs)
    p+='<p class="muted">BA 是各类召回率的平均。每项先在一个生成器内计算，controlled 在种子内等权合并两个生成器。跨数据集的分数按数据集等权。加粗仅表示样本均值最高。</p>'
    p+=detail('核对每个种子的末步结果',tb(['数据集','种子','EMA-R','定期','随机','对定期 / 点','对随机 / 点'],[[dslabel[v['dataset']],v['seed'],*top(v),delta(v['vs_periodic']),delta(v['vs_random'])] for v in z['pairs']if v['measure']=='BA' and v['sample']==s]))
    p+='<h3>哪些探针贡献了优势？</h3><p>每项在全部种子上取均值。最后一列为该项在多少个种子上同时超过定期和随机。</p>'
    for d in ds:
        sub=[v for v in z['tasks']if v['sample']==s and v['dataset']==d]
        hits=sum(v['strict_first']for v in sub)
        title=dslabel[d]+f'　·　{hits} / {len(sub)} 项平均 BA 领先'
        p+=detail(title,tb(['探针','类别数','EMA-R','定期','随机','对定期 / 点','对随机 / 点','种子内第一'],[[probe(v),v['classes'],*top(v),delta(v['vs_periodic']),delta(v['vs_random']),frac(v['first'],n)]for v in sub]),len(ds)==1)
    if s=='fresh':p+='<p class="muted">S1 θ 相对随机仅高 0.000572 个百分点，两组显示为 96.89%。按至少领先 0.1 个百分点计，6 项里只有 S3 局部分支一项仍领先。</p>'
    p+='<h3>更换任务权重，结果稳不稳？</h3>'
    metrics=[('BA','每项探针等权'),('equal_stage','三个阶段等权'),('chance_adjusted','校正随机基线'),('S1','仅 S1 任务'),('S2','仅 S2 任务'),('S3','仅 S3 任务'),('BA_orig8','仅原 8 个坐标'),('added_coords','开放新增坐标的差值 / 点')]
    changes=[]
    for k,label in metrics:
        v=srow(z,s,measure=k)
        changes.append([label,*top(v,'' if k=='added_coords'else '%'),delta(v['mean_vs_periodic']),delta(v['mean_vs_random']),frac(v['first'],v['n'])])
    p+=tb(['汇总口径','EMA-R','定期','随机','对定期 / 点','对随机 / 点','严格第一'],changes)
    p+='<p class="muted">阶段等权先平均各阶段内的任务，随后 S1、S2、S3 各占三分之一。校正随机基线用 (BA − 1/C) / (1 − 1/C)，BA 取 0–1，C 为类别数。各阶段分数都是用第 3000 步的模型测得，不能据此估计学习速度。</p>'
    p+='<p class="muted">只用原 8 个坐标时，在同一末步模型上屏蔽新增坐标、重新拟合探针。差值为完整读出减去受限读出，未扩维也计入。它能反映新增坐标里是否有可读信息，无法代表从没编辑过的模型。</p>'
    margins=[]
    for k,title in [('dataset_seed','数据集 × 种子'),('task_mean','阶段探针'),('task_seed','阶段探针 × 种子')]:
        r=[q for q in z['sensitivity']if q['sample']==s and q['unit']==k]
        margins.append([title,*[frac(i['wins'],i['n'])for i in r]])
    p+=detail('排除微小差异后还有多少次第一？',tb(['要求同时超过两者','大于 0 点','大于 0.1 点','大于 0.5 点','大于 1 点'],margins)+'<p>这些差值仅用于检查对微小差异的敏感性，没有据此调整参数。</p>')
    p+='<h3>相同编辑机会下，实际投入是多少？</h3>'
    r=[v for v in z['eff']if v['sample']==s]
    co=[v for v in r if v['method']=='ema_R']
    checks=sum(v['requests']for v in co)
    assert all(sum(v['requests']for v in r if v['method']==arm)==checks for arm in arms)
    p+=f'<p>每种方法共 {checks} 次申请，增加 {40*checks:,} 次优化器更新。扩维与不扩维分支各预热 20 步，部署其中一支，每次申请拒绝后也计入成本。相同更新数不能保证相同运行时间。</p>'
    p+=detail('查看申请、接受、平均末维和新增坐标贡献',tb(['数据集','方式','接受 / 申请','追加更新','平均末维','完整 BA','原 8 维 BA','读出差 / 点'],[[dslabel[v['dataset']],name[v['method']],frac(v['accepted'],v['requests']),v['extra_updates'],f"{v['mean_dim']:.2f}",pct(v['BA']),pct(v['BA_orig8']),delta(v['added'])]for v in r]))
    p+='<h3>切换后，谁最早申请？</h3>'
    q=trow(z,s)
    p+=f"<p>共 {q['n']} 个条件。EMA-R 的平均等待占比在其中 {q['earliest']} 个条件最短，同时 BA 第一的有 {q['fast_and_BA']} 个。下表中等待占比越低越好。</p>"
    data=[trow(z,s,d)for d in ds+(['all']if len(ds)>1 else [])]
    p+=tb(['数据集','EMA-R','定期','随机','等待最短','最快且 BA 第一'],[[dslabel[v['dataset']],*top(v,low=True),frac(v['earliest'],v['n']),frac(v['fast_and_BA'],v['n'])]for v in data])
    p+='<p class="muted">每次切换后，用本阶段首次申请距切换的步数除以该阶段总步数。整个阶段没有申请记为 100%。同一条件先平均两次切换及生成器，再比较三种方法。已知切换时刻只在训练后参与打分。</p>'
    cov=tb(['数据集','EMA-R 有申请','定期有申请','随机有申请','三组均申请的阶段'],[[dslabel[v['dataset']],*[frac(v[k+'_covered'],v['transitions'])for k in arms],v['common_n']]for v in data])
    cov+=f"""<p>这里统计每一个来源、种子和切换，controlled 有两个来源。仅看三组在同一阶段都申请过的 {q['common_n']} 次切换，三种方法平均等待 {q['ema_R_common_steps']:.1f}、{q['periodic_common_steps']:.1f}、{q['random_common_steps']:.1f} 步。这是有条件的描述。若直接按等待步数比较，未申请仍按全阶段计，EMA-R 在 {q['earliest_steps']}/{q['n']} 个条件下最快。</p>"""
    p+=detail('核对没申请的阶段及原始等待步数',cov)
    if s!='dev':
        dat=[v for v in z['ci']if v['sample']==s]
        p+='<h3>按完整种子重新抽样</h3>'
        p+=tb(['终点','对照','EMA-R 减对照 / 点','描述性 95% 区间','按种子胜出'],[[('多任务 BA ↑'if v['measure']=='BA'else '等待占比 ↓'),name[v['control']],fmt(v['mean_delta']),fmt(v['lo'])+' 至 '+fmt(v['hi']),frac(v['seed_wins'],v['n'])]for v in dat])
        p+='<p class="muted">每次把同一个种子下的两种生成器、所有探针、方法和数据集放在一起，等权汇总数据集后做 20,000 次配对自助抽样。区间描述种子波动，没有校正选参或多重比较。新种子仅含 controlled。</p>'
    if s=='fresh':
        p+='<p class="muted">原计划要求配对均值为正，且对两个对照的单侧符号检验各自 p ≤ 0.00625。对定期 p = 0.80615，对随机 p = 0.01929。原复核未通过。新增分析不改变这一判定。</p>'
    return p
def make():
    z=enrich();status=z['state']
    head=[];blocks=''
    for s in samples:
        a=srow(z,s);b=srow(z,s,unit='task_mean');t=trow(z,s)
        head.append([text[s],frac(a['first'],a['n']),frac(a['periodic_W'],a['n']),frac(a['random_W'],a['n']),frac(b['first'],b['n']),frac(t['earliest'],t['n'])])
        blocks+='<section class="pane" id="view-'+s+'">'+per_sample(z,s)+'</section>'
    top_tbl=tb(['样本','多任务 BA 第一','胜定期','胜随机','探针均值第一','申请等待最短'],head)
    common=[]
    for x in z['consistent']:
        if x['both']:
            v=next(s for s in z['tasks'] if s['dataset']==x['dataset'] and s['task']==x['task'] and s['sample']=='used')
            common.append([dslabel[x['dataset']],probe(x),delta(x['dev']),delta(x['used']),frac(v['first'],v['n'])])
    same=tb(['数据集','阶段探针','开发领先 / 点','旧种子领先 / 点','旧种子中严格第一'],common)
    content=(HERE/'template.html').read_text().replace('[[TOP]]',top_tbl).replace('[[STABLE]]',same).replace('[[PANELS]]',blocks)
    content=content.replace('[[AUDIT]]',f"已从 {status['refitted']} / 297 个冻结模型重建探针数据并重新评分，核实 {status['verified_tasks']:,} / 1,692 个任务分数及其受限读出。")
    assert '[['not in content
    (R/'index.html').write_text(content,encoding='utf-8')
    print('written',R/'index.html',len(content),status)
if __name__=='__main__':make()
