"""Offline panel and paper-facing tables. No fitting, calibration or outcome-based retuning."""
from analysis8 import *
T=dict(plain='不编辑',ema='EMA-R',periodic='定期',random='随机',unique='去重')
N=dict(controlled='controlled',cifar='CIFAR / CIFAR-C',dsprites='dSprites',shapes3d='Shapes3D',macro='四集等权',all='全部去重')
K=dict(gap='旧任务相对恢复缺口',seen='切换后全部任务平均 BA',ba_gain='每次申请后平均 BA 增益',old='旧任务 BA',new='新增任务 BA',end='切换后第 500 步 BA')
def sg(x):return '—'if x is None else '0.000' if abs(x)<1.e-9 else f'{x:+.3f}'
def pct(x):return '—'if x is None else f'{x:.3f}%'
def method(v,a):return v.upper().replace('5C','5-C')+' '+T[a]
def md(d):
    doc=[]
    def put(t):doc.append(t)
    def tab(cols,arr):
        def line(v):return '| '+' | '.join(map(str,v))+' |'
        put('\n'.join([line(cols),line(['---']*len(cols)),*map(line,arr)]))
    batches=['原报告','复核一','复核二','本轮独立复核']
    full=len(d['shared'])==12
    put('# 附录 · V5、V5-C、V6 的验收与时机')
    put('[交互面板](index.html) · [冻结方案](../plans/study.json) · [复算说明](../README.md) · [逐条检查](checks.csv) · [按种子汇总](seed_units.csv)')
    put(f"本轮 {len(d['verify'])}/60 条父轨迹，{len(d['shared'])}/12 个新种子完成全部配对。附录所列三批旧数据只用于解释设计动机，统计检验仅使用本次配对。")
    if full:
        original=exact(d['contrasts'],id=0,metric='seen')
        protection=exact(d['contrasts'],id=4,metric='seen')
        recovery=exact(d['contrasts'],id=2,metric='gap')
        grow=[exact(d['attribution'],cohort=3,arm=arm,op='grow')for arm in ['ema','periodic']]
        put('## 怎样读这次结果')
        put('**先看申请时机。** 各组申请总数相同。切换后 500 步内至少有一次申请即算命中，拒绝也计。四集等权后，'+ '，'.join(f"EMA-R 相对{T[q['against']]}为 {sg(q['advantage'])} 个百分点（校正 p = {q['holm']:.5f}）" for q in d['timing_contrasts'])+'。这项指标只表示切换后能否及时检查。')
        put(f"**再看下游收益。** V5 下 EMA-R 相对定期的全部任务平均平衡准确率（BA）差 {sg(original['advantage'])} 个百分点（校正 p = {original['holm']:.5f}）。扩维对各自窗口 BA 的贡献分别为 {sg(grow[0]['contribution'])} 和 {sg(grow[1]['contribution'])} 个百分点。只看报警次数会漏掉编辑收益的差别。")
        put(f"**最后看验收改进。** 固定 EMA-R，V5-C 相对 V5 的 BA 变化为 {sg(protection['advantage'])} 个百分点，按种子计 {protection['win']} 胜、{protection['tie']} 平、{protection['loss']} 负，属于探索性比较。固定 V5-C，EMA-R 相对定期的旧任务恢复缺口为 {sg(-recovery['advantage'])} 个百分点（越小越好，校正 p = {recovery['holm']:.5f}）。")
    if not full:put('**尚在运行。四集等权统计只使用五个来源都完成的种子。**')
    put('## V5 的原始证据和复核')
    header=['批次','种子数','EMA-R BA ↑','定期 BA','随机 BA','领先较强对照 / 点','逐对胜平负','EMA-R 窗口覆盖','每组申请']
    rows=[]
    for x in by(d['cohorts'],arm='ema'):
        j=x['cohort'];lead=exact(d['leader_history'],cohort=j,metric='seen')
        rows.append([batches[j],x['n'],*[pct(exact(d['cohorts'],cohort=j,arm=a)['seen']) for a in methods],
            sg(lead['advantage']),f"{lead['win']}/{lead['tie']}/{lead['loss']}",f"{x['hits']}/{x['events']}",x['requests']])
    tab(header,rows)
    put('原报告的平均 BA 相对不编辑增加 0.092 点，其中 dSprites 的 92813 种子在第二阶段的一次扩维贡献 0.063 点。这次编辑切换后窗口的 BA 比未编辑高 1.515 点，比同等预热高 1.575 点。两种参照用途不同。逐对胜平负逐个数据集、种子与当时更高的对照比较，控制数据先平均两个生成器。均值排名与逐对胜率可以不同。')
    put('### 各操作对 V5 的 EMA-R 相对未编辑 BA 差的贡献')
    tab(['批次','操作','总接受','窗内接受','申请后改善','申请后下降','窗口 BA 贡献 / 点','恢复缺口缩小 / 点'],[
        [batches[z['cohort']],z['op'],z['accepted'],z['inside'],z['pos'],z['neg'],sg(z['contribution']),sg(z['gap_help'])]for z in by(d['attribution'],arm='ema')])
    put('窗口贡献以同一父轨迹和切换为基准，按原有权重拆分，四行相加得到对不编辑的全部任务 BA 差。申请后改善按申请后 50、100、150、200 步相对等量预热的 BA 均差判断。操作类型没有随机分派，分解仅说明来源。')
    put('## 本轮实测')
    tab(['方案','旧任务相对缺口 ↓','全部任务 BA ↑','相对等量续训收益 / 点','申请','窗口内申请','保留','搜索更新','额外验收编码行'],[
        [method(z['version'],z['arm']) if z['arm']!='plain'else T['plain'],pct(z['gap']),pct(z['seen']),sg(z['ba_gain']) if z['arm']!='plain'else'—',
         z['N'],z['checks_in_window'],z['accepted'],z['updates'],z['extra_encodes']]for z in by(d['groups'],dataset='macro')if z['arm']!='plain'or z['version']=='v5'])
    put('V5-C 仅当 V5 原候选属于剪枝、合并时，复用 V6 的旧表征和当前输入检查。其余均沿用 V5。V6 对所有通过初筛的编辑额外检查。三版在同一个实际申请上决定是否保留相同候选，拒绝后不改选。')
    if full:
        for k in ('gap','seen','ba_gain'):
            put('### '+K[k])
            tab(['版本','数据集','EMA-R','定期','随机','不编辑','领先较强对照 / 点','胜平负'],[
                [z['version'].upper().replace('5C','5-C'),N[z['dataset']],*[(sg if k=='ba_gain'else pct)(z[a])for a in methods],
                pct(z['plain']) if k!='ba_gain'else '—',sg(z['vs_stronger']),f"{z['win']}/{z['tie']}/{z['loss']}"]for z in by(d['leaders'],metric=k)])
        put('## 事先确定的任务比较')
        put('优势为正代表前一个更好。按种子配对，双侧符号翻转检验，在零假设下要求配对差的符号可交换。沿用原始方案，原 V5 有四项检验，保护压缩有三项检验，两组各做 Holm 校正。整种子重抽 20000 次得到描述性百分位区间。本轮另行锁定的 V5-C 平均 BA 对照检验见主报告。')
        tab(['前组','参照','终点','平均优势 / 点','95% 区间','胜平负','校正 p'],[
            [method(r['v1'],r['a']),method(r['v2'],r['b']),K[r['metric']],sg(r['advantage']),sg(r['lower'])+' 至 '+sg(r['upper']),f"{r['win']}/{r['tie']}/{r['loss']}",f"{r['holm']:.5f}"]for r in d['contrasts']if r['holm']is not None])
        put('## 时机和收益分别核对')
        tab(['方式','窗口命中数','100 步','150 步','200 步','500 步','未命中计 500 步的平均时延','错配切换时刻后的 500 步'],[
            [T[r['arm']],str(r['hit'])+'/'+str(r['windows']),*[pct(r['h'+str(i)]) for i in [100,150,200,500]],round(r['delay'],1),pct(r['placebo'])]for r in by(d['timing'],dataset='macro')])
        tab(['EMA-R 对照','500 步命中率差 / 点','95% 区间','Holm p'],[
            [T[r['against']],sg(r['advantage']),sg(r['lower'])+' 至 '+sg(r['upper']),f"{r['holm']:.5f}"]for r in d['timing_contrasts']])
        tab(['方案','全部申请','窗口内保留','其中改善','其中下降','窗外改善','平均末维','检查秒数','额外验收秒数'],[
            [method(z['version'],z['arm']),z['requests'],z['accepted'],z['positive'],z['neg'],z['offwindow_positive'],round(z['avg_dim'],3),round(z['search_seconds'],1),round(z['extra_seconds'],1)] for z in d['chain']])
    put('原始次数含两个 controlled 生成器，百分比则先在受控数据内部平均，再四集等权。每次独立分支，末维按每次申请结束时统计。时机对照使用 EMA-R 实际申请数与共同梯度资格列表做事后匹配，适用于单次时机比较。无申请、拒绝和窗口外检查均保留在账本中。切换后命中不代表提前预警。新训练种子复用历史原图角色，不等于全新数据测试或连续部署。')
    put('## 稳定流')
    tab(['来源','自然申请','强制检查','V5','V5-C','V6'],[[x[k]for k in ['source','requests','forced','accepted_v5','accepted_v5c','accepted_v6']]for x in d['stable']])
    put('五个来源各一条短稳定流，强制检查只衡量验收宽松程度，不能用来证明实际误报相等。')
    return '\n\n'.join(doc)+'\n'
def render(d):
    from history8 import historic
    from timing8 import timing
    from chain8 import describe
    d.update(historic(d));d.update(timing(d));d.update(describe(d))
    small={k:d[k] for k in 'verify shared groups leaders seed_units cases tasks events checks applications contrasts impact operations stable timeline timing timing_contrasts chain cohorts attribution omit cases_ema leader_history'.split()}
    payload=json.dumps(small,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/')
    src=(ROOT/'panel8.html').read_text(encoding='utf-8')
    for k,val in [('APPENDIX.md',md(d)),('details.html',src.replace('<!--DATA-->',payload))]:
        p=REPORT/k;t=p.with_suffix('.tmp');t.write_text(val,encoding='utf-8');t.replace(p)
if __name__=='__main__':render(build())
