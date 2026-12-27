"""Descriptive first-request audits. Never reselect, train or alter policy outcomes."""
from paired import *
def breakdown(records,metadata):
    out=[]
    for r in records:
        fr=r['forks']
        for x in metadata[trial_key(r)]['events']:
            if x['request']!=1 or x['policy']!='G_ema':continue
            op=x['op'];gain=fr['by_arm'][op]['gain']
            raw=x['confirm_J']+x['P3']
            passes=bool(x['passes']);before=x['confirm_repr']>0 and raw>=0
            if x['confirm_repr']<=0:reason='repr'
            elif raw<0 and not passes:reason='J_before_penalty'
            elif not passes:reason='P3'
            else:reason='pass'
            out.append(dict(**identity(r),op=op,proposal=x['position'],rank=x['rank'],J_margin=x['J_margin'],
                        G_pass=bool(x['G_eligible']),confirm_repr=x['confirm_repr'],confirm_J_before_P3=raw,P3=x['P3'],
                        confirm_J=x['confirm_J'],confirm_pass=passes,confirm_reason=reason,would_pass_no_P3=before,
                        probe_gain_vs_null=gain,positive=win(gain,0)>0,C_top=fr['nominees']['C']==op,
                        G_top=fr['nominees']['G']==op,C_used=fr['decisions']['C']==op,G_used=fr['decisions']['G']==op,
                        pool=fr['pool']))
    return out
def breakdown_text(items):
    grow=[x for x in items if x['op']=='grow']
    if not grow:return ''
    up=[x for x in grow if x['positive']]
    miss=[x for x in up if not x['G_pass']]
    fail=[x for x in miss if not x['confirm_pass']]
    return (f"首次扩维候选在 {len(up)} / {len(grow)} 个条件的后续探针上超过只预热。"
            f"这 {len(up)} 个中有 {len(miss)} 个被 G 提前筛掉。若只逐项核对已记录的确认分数，"
            f"被提前筛掉的正收益扩维中有 {len(miss)-len(fail)} 个能通过确认，"
            f"{sum(x['confirm_reason']=='repr'for x in fail)} 个表征余量不足，"
            f"{sum(x['confirm_reason']=='J_before_penalty'for x in fail)} 个表征达标但扣罚前自身损失余量就为负，"
            f"{sum(x['confirm_reason']=='P3'for x in fail)} 个仅因 P3 未过。"
            "这是对已记录分数的分解，没有重跑去掉 P3 的策略。")
