"""Slim, offline result page for the selected setting and its count-matched check."""
from audit_selected import *
from html import escape
import review_blocks as rb
title={'controlled':'controlled','cifar':'CIFAR / CIFAR-C','dsprites':'dSprites','shapes3d':'Shapes3D'}
methods={'ema_R':'EMA-R','periodic':'定期','random':'随机'}
def num(v):return f'{v:.2f}%'
def write():
 d=load(R/'selected.json')
 rows=d['summary']
 def values(ds,m,s):return {x['arm']:x for x in rows if x['dataset']==ds and x['split']==s and x['mode']==m}
 def mainrows(m,s):
  out=[]
  for k,desc in title.items():
   v=values(k,m,s)
   scores=[v[a]['BA']for a in policies]
   diff=scores[0]-max(scores[1:]);cls='good'
   out.append(f'<tr><td>{desc}</td>'+''.join(f'<td class="{cls if b==max(scores) else "num"}">{num(b)}</td>'for i,b in enumerate(scores))+f'<td>{diff:+.3f}</td><td>{v["ema_R"]["requests"]-v["ema_R"]["deadlines"]} / {v["ema_R"]["requests"]}</td></tr>')
  return '<div class="scroll"><table><thead><tr><th>数据集</th><th>EMA-R</th><th>定期</th><th>随机</th><th>相对更强对照 / 点</th><th>EMA-R 自然申请 / 总计</th></tr></thead><tbody>'+''.join(out)+'</tbody></table></div>'
 def check_row(m,s):
  return [title[k]for k in title if values(k,m,s)['ema_R']['BA']>max(values(k,m,s)[a]['BA']for a in policies[1:])]
 def lat(s):
  return [x for x in rows if x['mode']=='natural'and x['split']==s]
 def ledger(s):
  html=[]
  for r in lat(s):
   html.append(f"""<tr><td>{title[r['dataset']]}</td><td>{methods[r['arm']]}</td><td>{r['traj']}</td><td>{r['requests']}</td><td>{r['accepted']}</td><td>{r['dim']:.2f} ({r['minimum_dim']}–{r['maximum_dim']})</td><td>{r['all_extra']}</td><td>{r['kept_extra']}</td><td>{r['seconds']:.1f}</td><td>{r['BA']:.2f}%</td></tr>""")
  return '<div class="scroll"><table><tr><th>数据集</th><th>时机</th><th>轨迹</th><th>申请</th><th>接受</th><th>末维均值（范围）</th><th>额外更新</th><th>保留更新</th><th>编辑秒数</th><th>BA</th></tr>'+''.join(html)+'</table></div>'
 def checks(m):
  r=''
  for v in d['comparisons']:
   if v['split']!='check' or v['mode']!=m:continue
   r+=f"""<tr><td>{title[v['dataset']]}</td><td>{methods[v['peer']]}</td><td>{v['delta']:+.3f}</td><td>{v['win']} / {v['tie']} / {v['loss']}</td><td>{v['p']:.5f}</td></tr>"""
  return '<div class="scroll"><table><tr><th>数据集</th><th>对照</th><th>EMA-R 均值差 / 点</th><th>胜 / 平 / 负</th><th>单侧 p</th></tr>'+r+'</table></div>'
 def outcomes(m):
  vals=check_row(m,'check')
  return (f'有 {len(vals)}/4 个数据集的 EMA-R 均值同时超过两个对照，具体为 '+'、'.join(vals)+'。') if vals else '四个数据集中，没有一个的 EMA-R 均值同时超过两个对照。'
 full=sum(r['requests']for r in rows if r['mode']=='natural'and r['arm']=='ema_R')
 page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>EMA-R · 同一组参数的四数据集复核</title>
 <meta name="viewport" content="width=device-width,initial-scale=1"><style>
 *{box-sizing:border-box}body{margin:0;background:#f3f6f6;color:#162f40;font:16px/1.65 -apple-system,BlinkMacSystemFont,'PingFang SC',sans-serif;font-variant-numeric:tabular-nums}
 header{background:#13354b;color:#fff;padding:32px 6%}header>div,main{max-width:1100px;margin:auto}main{padding:20px}
 h1{font-size:clamp(24px,4vw,36px);line-height:1.35;margin:7px 0 12px}h2{font-size:22px;margin:0 0 10px}p{margin:10px 0}
 .flag{font-size:13px;color:#86e4d3;letter-spacing:2px}header p{color:#cfe0ed}section{background:white;border-radius:15px;border:1px solid #d8e4e6;padding:22px 27px;margin-bottom:18px}
 small,.small{font-size:14px;color:#536976}.scroll{overflow:auto}table{width:100%;white-space:nowrap;border-collapse:collapse;font-size:15px}td,th{padding:10px 9px;text-align:right;border-bottom:1px solid #e7ecef}th{font-weight:600;background:#e9f1f4}td:first-child,th:first-child{text-align:left}
 .good{font-weight:700;color:#006d5e;background:#e9f8f2}.note{padding:12px 15px;border-left:4px solid #ad661f;background:#fff5e5}.accent{color:#04796c;font-size:13px;font-weight:bold;letter-spacing:2px}
 a{color:#087268;text-decoration:none;margin-right:16px}details{margin-top:14px}summary{cursor:pointer;color:#067567;font-weight:600}code{word-wrap:break-word;background:#eff3f6;padding:3px 6px}
 .tiles{display:flex;flex-wrap:wrap;gap:16px}.tiles div{flex:1 1 165px;border-top:2px solid #017a70;padding-top:9px}.tiles b{display:block;font-size:20px}
 @media(max-width:720px){main{padding:10px}section{padding:14px}td,th{font-size:13px}h2{font-size:19px}}
 """+rb.css+"""</style><body>"""
 page+='''<header><div><div class="flag">SOMA　/　同一套参数 · 四数据集</div><h1>等待 100 步再扩维，优势能重复吗？</h1><p>四个数据集　/　固定两次扩维与无兜底申请次数匹配　/　2026 年 12 月 17 日完成</p></div></header><main>'''
 page+=rb.start()
 page+=f"""<section id="fixed"><div class="accent">01　开发筛选 · 每个数据集 3 个种子</div><h2>固定两次扩维，在开发期找到一条四项领先的规则</h2>
 <div class="tiles"><div>起始潜维<b>4 共享 + 4 私有</b></div><div>确认后等待<b>100 步</b></div><div>编辑<b>两次 Grow 至 10 维</b></div><div>目标<b>末步任务平均 BA</b></div></div>
 <p>16 条规则从 controlled 开始逐数据集筛选，只保留每项都胜出的方案。入选规则只检测上升。下面只列入选方案，开发成绩参与了选参。正差表示同时超过两个对照，单位为百分点。</p>
 {mainrows('fixed','dev')}
 <p class="note">CIFAR 的三次首次检查都在第 1650 步到期执行。这个优势属于“EMA-R 加到期兜底”的组合，不能全部归给自然报警。</p>
 </section><section><div class="accent">02　相同配置 · 12 个新种子</div><h2>预先锁定参数后的复核</h2>
 <p>{outcomes('fixed')}未满足四组同时稳定领先的标准。没有用这批成绩重新挑选参数。CIFAR 对定期为 6 胜 6 负，对随机为 8 胜 4 负。固定组的 8 项配对检验均未达到预设显著性门槛。</p>
 {mainrows('fixed','check')}
 <p class="small">每种方式在复核中均有 120 次申请、120 次扩维、4800 次额外更新。所有方法最终均为 10 维。CIFAR 的 12 个复核种子均由截止规则触发首次检查。controlled 的两种生成器先在同一个种子内平均。表中申请次数汇总全部轨迹。试验按 12 个配对种子统计。</p>
 <details><summary>查看配对检验</summary>{checks('fixed')}<p>单侧配对符号检验，精确平局剔除，8 项比较采用 0.00625 门槛。小样本差异不宜解读成普遍优势。</p></details></section>"""
 page+=f"""<section id="natural"><div class="accent">03　无兜底 · 事后匹配申请次数</div><h2>先让 EMA-R 申请，再给每个对照相同的次数</h2>
 <p>75 组三方配对全部完成，包含开发与复核。每种方式总计 {full} 次申请，拒绝也计数。定期和随机只使用本条 EMA-R 的总申请数 N，拒绝不补。总次数要等 EMA-R 走完才能知道。</p>
 <h3>12 个复核种子</h3>{mainrows("natural","check")}<p>{outcomes("natural")}定期的样本均值在四个数据集均为最高，领先 EMA-R 0.071 至 0.488 个百分点。观察到的差距不足以确立稳定排名。</p>
 <details><summary>对照原来的 3 个开发种子</summary>{mainrows("natural","dev")}{ledger("dev")}</details>
 <p class="note">这里同时改成收益为正才扩维。两种协议的差异不能只归因于移除兜底。一次申请可被拒绝，故同次数也可能产生不同的最终维度。</p>
 <h3>12 个新种子的实际编辑和计算量</h3><p>每种方式申请 109 次，多做 4360 次更新。EMA-R、定期、随机分别接受 63、69、57 次。</p>{ledger("check")}
 <p class="small">申请、接受、更新与秒数均按轨迹求和。每次多算 40 次更新，最终路径保留 20 次。秒数包含取数、复制与设备同步，同机并发时不可当作独占硬件测速。</p>
 <details><summary>查看无兜底组复核的配对差</summary>{checks('natural')}<p>自然次数对照的统计量仅作描述。</p></details></section>
 {rb.where()}{rb.gate()}{rb.drilldown()}
 <section id="params"><div class="accent">07　训练参数与原始记录</div><h2>哪些设定适合比较，哪些还要验证？</h2>
 <p>两组都从共享 4 维加私有 4 维开始，只有一个节点、零条边。每次 Grow 仅为共享潜变量加一维。三种方式的起点、主训练样本顺序与探针划分相同，候选扩维和不扩维都从同一决策快照预热 20 步。</p>
 <div class="formula">J = 高斯负对数似然 + 0.01 × (KL<sub>共享</sub> + KL<sub>私有</sub>) + 0.1 × 分离项 + 0.1 × 利用率项</div><p>Adam 学习率 0.001，batch 128，3000 步，K=1。采用统一高斯负对数似然，σ=0.1，KL 权重 0.01，分离与利用率项均为 0.1。数据类型不同，图像使用卷积，controlled 使用 MLP。单节点下利用率项恒为 0。高斯重构项按输入坐标求和，图像和 64 维观测的正则项相对强度可能不同。dSprites 本轮也用高斯目标，不能与早先的二元交叉熵成绩直接比较。</p>
 <p><code>R = ln(max(λmax, 10⁻¹²) / 4)</code>。参考更新率 0.005，投影与窗口均为 64。每 10 步检查连续两个十步块，用前 20 块中位数和 MAD 标准化。上升分数大于 6.96176668444 后再训练 100 步才检查。</p>
 <p>报警阈值取自 dSprites 和 Shapes3D 的 3780 个历史非切换检查点的 99.9% 分位数。没有在其余两域独立验证实际误报水平一致。等待 100 步来自 16 条规则的筛选，不能当作普遍最优值。</p>
 <p>固定组的定期时刻为 1080 和 2230，随机组在两个规定时段各抽一次。无兜底组在 610 到 2800 步内安排 N 次，间隔至少 320 步。随机使用独立种子。N 仅指申请数，最终维数和运行时间可能不同。</p>
 <p class="note">下一步建议先在独立数据上检验上行和下行是否都需要触发。另在相同检查快照下单独验证短期拟合收益能否预测长期任务收益。保留这批复核结果，避免用它再筛参数。</p>
 <p class="small">图像实验复用同一批数据来源。新种子改变训练随机性与切换时间，没有提供独立外部数据验证。每个数据集内的任务等权。BA 为每类召回率的平均值。不同数据集的任务难度不同，只作同行比较。三个开发种子与十二个复核种子分开报告。</p>
 <p class="small"><a href="summary.csv">汇总表</a><a href="task_results.csv">全部任务</a><a href="comparisons.csv">配对检验</a><a href="switch_response.csv">切换命中</a><a href="switch_direction.csv">读数方向</a><a href="cifar_windows.csv">CIFAR 逐步读数</a><a href="timing_summary.csv">相同检查时刻</a><a href="matched_seeds.csv">验收规则对照</a><a href="progress.html">完成清单</a></p>
 <a href="../SETTINGS.md">完整公式与设定</a><a href="paired.csv">逐种子成绩</a><a href="trajectories.csv">每条轨迹与计算量</a><a href="events.csv">每次申请与验收</a><a href="verification.json">核验记录</a></section></main></body></html>"""
 tmp=R/'index.html.tmp';tmp.write_text(page);tmp.replace(R/'index.html')
 print('Report',len(page),outcomes('fixed'),outcomes('natural'))
if __name__=='__main__':write()
