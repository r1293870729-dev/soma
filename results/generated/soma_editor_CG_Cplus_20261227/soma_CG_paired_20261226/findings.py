"""Describe the prespecified comparisons. No intermediate significance testing."""
from paired import *
import screen_notes
def diag(records,metadata):
    out=[]
    for r in records:
        fr=r['forks']
        if not fr['by_arm']:continue
        h=fr['by_arm'];c=fr['nominees']['C'];g=fr['nominees']['G']
        ce,ge=[fr['decisions'][k]for k in ('C','G')]
        y=next((v for v in metadata[trial_key(r)]['events']if v['policy']=='G_ema'and v['request']==1 and v['op']==c),None)
        gap=h[ge]['ba']-h[ce]['ba']
        out.append(dict(**identity(r),C_top=c,G_top=g,C_deployed=ce,G_deployed=ge,
           filtered=bool(y and not y['G_eligible']),can_pass=bool(y and y['passes']),
           C_top_delta=h[c]['gain']if c is not None else None,
           G_minus_C=gap,change=win(gap,0),pool=fr['pool']))
    return out
def diagnostic_text(a):
    if not a:return '尚无可评估的首次申请。'
    changes=[x for x in a if x['C_top']!=x['G_top']]
    strict=[x for x in a if x['filtered'] and x['can_pass']]
    lost=sum(x['C_top_delta']>EPS and x['G_minus_C']<-EPS for x in strict)
    avoided=sum(x['C_top_delta']<-EPS and x['G_minus_C']>EPS for x in strict)
    return (f"共 {len(a)} 个条件有首次申请，其中 {len(changes)} 次改变提名。"
            f"在改变提名的条件里，按之后五个时点的平均任务 BA，G 的实际决策相对 C 为 "
            f"{sum(x['change']==1 for x in changes)} 胜、{sum(x['change']==0 for x in changes)} 平、{sum(x['change']==-1 for x in changes)} 负。"
            f"G 筛掉了 {len(strict)} 个能通过确认的 C 首选，其中 {lost} 个还同时优于不编辑和 G 实际决策，"
            f"另有 {avoided} 个同时低于这两者。")
def create(report,rows,meta,votes,tests):
    statuses=report['datasets']
    a=diag(rows,meta);csvout('first_choice',a)
    part=screen_notes.breakdown(rows,meta);csvout('screen_audit',part)
    date=time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(report['updated']))
    story=['# SOMA　C 与 G 的配对复核',f"{date} 更新　·　{report['state']}　·　{len(rows)} / 120 个已核验条件　·　{len(votes)} / 48 张完整种子票",
           '主指标为两次切换后 500 步内的任务平均 BA。用同一规则内的 EMA-R、定期和随机比较时机。同一时刻只预热和完全不改模型结构分别控制额外更新及普通训练。原始分数保留全精度计票，表内显示三位小数。',*report['notices']]
    for d,label in DS.items():
        x=statuses[d];n=x['paired']
        story.extend(['## '+label,f"已核验 {x['done']} / {x['goal']} 个条件，{n} / 12 个种子可计票。"])
        if n:
            lines=['| 提名 | EMA-R | 定期 | 随机 | EMA 同时刻只预热 | 完全不编辑 | 三者独得第一次数，按 EMA / 定期 / 随机 | 并列 | EMA 胜四对照 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
            for g in RULES:
                y=x['rules'][g];m=y['mean']
                nums=' | '.join(f'{m[j]:.3f}%'for j in [g+'_ema',g+'_periodic',g+'_random','warm_'+g+'_ema','plain'])
                lines.append(f"| {g} | {nums} | {y['ema']} / {y['periodic']} / {y['random']} | {y['tie']} | {y['all_win']} |")
            story.append('\n'.join(lines))
            t=x['rules']['G']['comparisons']['C_ema']
            story.append(f"同用 EMA-R，G 对 C 为 {t['W']} 胜、{t['T']} 平、{t['L']} 负，配对中位差 {t['median_pp']:+.3f} 个百分点。")
            if n<12:story.append('复核尚未结束，不能提前确定胜者。')
            else:
                for g in RULES:
                    q=x['rules'][g];s=next((TN[z]for z in T if q[z]>=7),None)
                    story.append(g+' 的时机比较中，'+(s+' 在本批种子中严格第一超过半数。'if s else '没有策略取得严格多数。')+
                            f"EMA-R 同时超过定期、随机、只预热和完全不编辑的次数为 {q['all_win']} / 12。")
        else:story.append('尚无完整种子。未完成的条件不提前计票。')
        story.append('首次申请诊断　'+diagnostic_text([z for z in a if z['dataset']==d]))
        if x['done']:
            story.append('探索性分解　'+screen_notes.breakdown_text([z for z in part if z['dataset']==d]))
        if n==12 and tests and 'p_holm'in tests[0]:
            adj=[LABEL[z['reference']] for z in tests if z['dataset']==d and z['p_holm']<=0.05]
            story.append('20 项检验校正后，G 的 EMA-R 获得单侧优势证据的比较对象为'+('、'.join(adj)if adj else '零项')+'。')
    story+=['## 解释边界','首次申请使用同快照、同输入、同预热，部署后各自跟踪到申请后第 300 步。后续结果不参与提名或确认。controlled 另生成诊断样本。图像候选诊断复用开发探针，按探索性结果解读。条件数与候选数均不能替代独立种子票。',
       '这是按实际申请总次数事后匹配的比较。请求次数在各自的 C 或 G 内匹配。两条策略编辑后路径会分化，后续次数可能不同。20 项预定检验只在全部成对结果到齐后计算。没有足够证据时保留未定结论。']
    save(OUT/'findings.md','\n\n'.join(story)+'\n')
