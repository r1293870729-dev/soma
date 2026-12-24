"""Publish the prespecified V5-C analysis only once all the new data pass verification."""
from timing_comparison import *
from summarize4 import save
def pf(x):return f'{x:.4f}%'
def df(x):return f'{x:+.4f}' if abs(x)>=.00005 else '0.0000'
def get(rows,**kw):
    arr=[x for x in rows if all(x[k]==v for k,v in kw.items())]
    assert len(arr)==1,kw
    return arr[0]
def sample_lead(r):
    return '、'.join(labels[k]for k in policies if abs(max(r[a]for a in policies)-r[k])<1e-9)
def build_text(d):
    oldg,newg,both=[get(d['groups'],batch=b,dataset='macro')for b in ['before','added','pooled']]
    strong=[labels[r['dataset']]for r in d['groups']if r['batch']=='added'and r['dataset']!='macro'and r['passes']]
    led=[labels[r['dataset']]for r in d['groups']if r['batch']=='added'and r['dataset']!='macro'and r['over_best']>1.e-9]
    opening=('独立复核支持 EMA-R 的四集平均 BA 高于两种对照。' if newg['passes'] else '独立复核未能确认 EMA-R 的四集平均 BA 同时高于定期和随机。')
    d['headline']=opening
    d['overview']=f"新增 12 个种子中，{sample_lead(newg)} 的四集等权平均 BA 最高。EMA-R 相对均值较高对照的差为 {df(newg['over_best'])} 个百分点。合并 24 个种子的描述性差值为 {df(both['over_best'])} 个百分点。"
    d['ds_note']=f"新增样本里，EMA-R 在 {len(led)}/4 个数据集上均值同时领先"+('（'+'、'.join(led)+'）' if led else '')+f"。逐数据集校正后，{len(strong)}/4 个数据集达到两项对照均优的标准"+('（'+'、'.join(strong)+'）'if strong else '')+'。'
    main=[q for q in d['tests']if q['batch']=='added'and q['dataset']=='macro']
    d['summary_tests']='四集等权平均 BA 与两组对照的配对检验中，'+'，'.join(f"相对{labels[q['control']]}为 {df(q['delta'])} 个百分点（{q['wins']} 胜、{q['ties']} 平、{q['losses']} 负，校正 p = {q['holm']:.5f}）" for q in main)+'。'
    hit=load_csv('reports/timing_contrasts.csv')
    d['hit_tests']='按切换后 500 步内是否提出申请计，'+'，'.join(f"EMA-R 相对{labels[q['against']]}的四集等权命中率差为 {df(float(q['advantage']))} 个百分点（校正 p = {float(q['holm']):.5f}）"for q in hit)+'。这两项沿用单独的时机检验，不衡量任务成绩或提前预警。'
    drivers=[]
    for ctrl in ['periodic','random']:
        target='delta_'+ctrl
        for k in sets:
            t=get(d['tests'],batch='added',dataset=k,control=ctrl)
            drivers.append(dict(control=ctrl,dataset=k,contribution=t['delta']/4))
        equal(sum(x['contribution']for x in drivers if x['control']==ctrl),get(main,control=ctrl)['delta'])
    d['drivers']=drivers
    report('v5c_contributions',drivers)
    doc=['# 固定 V5-C 后，EMA-R 能否改善下游任务表现？',
         '[交互主报告](index.html)　·　[逐轨迹与编辑附录](details.html)　·　[验收结果](APPENDIX.md)　·　[冻结方案](../plans/timing_replication.json)',
         '**'+opening+'** '+d['overview']+d['ds_note'],d['summary_tests']]
    def table(head,data):
        def line(row):return '| '+' | '.join(map(str,row))+' |'
        doc.append('\n'.join([line(head),line(['---']+['---:']*(len(head)-1)),*map(line,data)]))
    doc.extend(['## 比较口径',
        '在看到新增成绩前，固定 12 个新种子 122411 至 122422。每个种子包含 controlled 两种生成器以及 CIFAR / CIFAR-C、dSprites、Shapes3D 共 5 条未编辑父轨迹。每条训练 3,000 步。模型、原图划分、触发器、双门、四个操作、P3 和 V5-C 验收均沿用原方案。对照方法只取得每条 EMA-R 的申请次数和共同可选时点。申请被拒也计入，零申请保留，不补申请。',
        '每次切换后取第 1、50、100、…、500 步，共 11 个读数。对已出现任务的线性探针平衡准确率（BA）做等权平均。先平均两次切换，再在 controlled 内平均两种生成器，最后四集等权。BA 越高越好。每个种子构成一组配对，不把窗口、任务或两个生成器当成独立种子。',
        '本次针对用户所问的 V5-C 平均 BA 做独立追加检验。原有旧任务恢复缺口仍另报。新增 12 个种子用于推断，原 12 个和合并 24 个仅作描述。各行的差值为 EMA-R 减去两种对照均值中的较大者。胜平负在每个种子内与该种子得分更高的对照比较。两者的计算顺序不同。'])
    for b in ['added','before','pooled']:
        doc.append('## '+labels[b]+(' · 描述性结果'if b!='added'else ' · 独立复核'))
        table(['数据集','EMA-R','定期','随机','不编辑','对较强对照 / 点','胜 / 平 / 负'],[[labels[q['dataset']],*[pf(q[a])for a in arms],df(q['over_best']),f"{q['wins']} / {q['ties']} / {q['losses']}"]for q in d['groups'] if q['batch']==b])
        if b=='added':
            doc.append('### 新增样本的配对检验')
            doc.append('配对差的正值表示 EMA-R 得分更高，单位为百分点。以训练种子为重抽单位给出 20,000 次配对自助法的描述性 95% 区间。对 12 个配对差枚举 4,096 种正负号组合，双侧检验假设零假设下差值符号可交换。四集平均的两项对照为一组，逐数据集的八项对照为另一组，组内分别做 Holm 校正。只有两项差值都为正并且两项校正 p 均小于 0.05，才判为同时优于两种对照。区间未做同时校正。')
            table(['范围','对照','平均差 / 点','描述性 95% 区间','胜 / 平 / 负','校正 p','去掉任一种子后的均差范围'],[[labels[q['dataset']],labels[q['control']],df(q['delta']),df(q['lo'])+' 至 '+df(q['hi']),f"{q['wins']} / {q['ties']} / {q['losses']}",f"{q['holm']:.5f}",df(q['loo_min'])+' 至 '+df(q['loo_max'])]for q in d['tests']if q['batch']==b])
    doc.append('## 哪些数据集影响四集平均差')
    doc.append('各数据集的贡献为该集平均 BA 差除以四。每列相加得到总体差，单位为百分点，末位受四舍五入影响。这里按固定权重分解均值，不对单一数据集作因果推断。')
    table(['数据集','相对定期的贡献','相对随机的贡献'],[[labels[k],*[df(get(drivers,dataset=k,control=a)['contribution'])for a in ['periodic','random']]]for k in sets])
    doc.append('## 新增样本的触发、编辑与任务恢复')
    doc.append(d['hit_tests'])
    doc.append('命中只要求切换后 500 步内至少申请一次，接受与否另算。命中数为原始窗口计数，命中率按四集等权。旧任务相对恢复缺口越低越好。搜索预算含四个候选与等量预热的原结构。相同时点复用一次实测，表格按各策略单独执行时所需的预算报告。')
    table(['方式','申请','命中窗口','四集命中率','接受','扩维 / 拆分 / 合并 / 剪枝','候选与原结构预热更新','保护检查编码行','旧任务恢复缺口'],[
        [labels[q['arm']],q['N'],f"{q['checks_in_window']}/{q['nwindows']}",pf(q['h500']),q['accepted'],' / '.join(str(q[k])for k in ['grow','split','merge','prune']),q['updates'],q['extra_encodes'],pf(q['gap'])] for q in d['costs']if q['batch']=='added'and q['dataset']=='macro'])
    doc.append('旧任务相对恢复缺口沿用原扩展组的三项校正。表中差值取对照缺口减去 EMA-R 缺口，正数表示 EMA-R 恢复更好。')
    table(['对照','平均缺口优势 / 点','校正 p'],[[labels[r['b']],df(r['advantage']),f"{r['holm']:.5f}"] for r in d['gap']])
    doc.append('## 新增 12 组逐种子成绩')
    table(['种子','EMA-R','定期','随机','比定期 / 点','比随机 / 点','各组申请','接受（EMA-R / 定期 / 随机）'],[
        [r['seed'],*[pf(r[a])for a in policies],df(r['delta_periodic']),df(r['delta_random']),r['N'],' / '.join(str(r[a+'_accepted'])for a in policies)] for r in d['paired']if r['batch']=='added' and r['dataset']=='macro'])
    doc+=['## 如何界定证据',
         '本轮沿用历史原图划分。它检验对训练随机性和切换时刻的稳健性。每个决策从未编辑父快照单独分支，使用事后次数匹配。命中变化的能力、保留编辑的次数、实际下游表现分别计分。不能从 500 步内的命中数推断提前预警，也不能将该对照外推为连续多次编辑部署或新图像测试。',
         '同一对照的两批训练种子都保留。早前固定 EMA-R 比较 V5-C 与 V5 的 10 胜、2 平、0 负只对应验收改进，本表始终固定 V5-C，比较触发时机。',
         '[各数据集汇总](v5c_groups.csv) · [逐种子数据](v5c_paired.csv) · [全部对照](v5c_tests.csv) · [申请和费用](v5c_costs.csv) · [核验记录](validation.json)']
    return '\n\n'.join(doc)+'\n'
def publish():
    assert read('reports/validation.json')['passed']
    data=combined()
    data['gap']=[z for z in read('reports/metrics.json')['contrasts'] if z['family']=='compression'and z['id']in(2,3)and z['metric']=='gap']
    assert len(data['gap'])==2
    doc=build_text(data);save('comparison.json',data)
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/')
    template=(ROOT/'timing_panel.html').read_text()
    assert template.count('<!--TIMING-->')==1
    for file,s in [('RESULTS.md',doc),('index.html',template.replace('<!--TIMING-->',payload))]:
        p=REPORT/file;tmp=p.with_suffix('.partial');tmp.write_text(s,encoding='utf-8');tmp.replace(p)
    print(data['headline'],data['overview'],data['ds_note'],flush=True)
if __name__=='__main__':publish()
