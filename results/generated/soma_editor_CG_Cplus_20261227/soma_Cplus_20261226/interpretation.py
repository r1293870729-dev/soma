"""Separate increased editing from a relative advantage in timing."""
from analysis import *
def lines(z,votes):
    if not z['seeds']:return []
    text=[]
    for g in RULES:
        m=z['tables'][g]['timing']['ema']
        if not m['n']:
            text.append(NAME[g]+' 的 EMA-R 没有申请编辑。')
        else:
            text.append(f"{NAME[g]} 的 EMA-R 接受 {m['accepted']} / {m['n']} 次申请，平均末维 {m['dim']:.2f}。")
    m=z['tables']['Cplus']['timing']
    if m['ema']['n'] and all(x['n']==x['accepted']for x in m.values()):
        text.append('C+ 三种时机的申请都获接受。在这些记录上无法区分验收选择性与直接接受首选的效果。')
    elif m['ema']['n'] and m['ema']['n']==m['ema']['accepted']:
        text.append('这批 C+ 的 EMA-R 申请全部获接受，尚无法判断其验收规则比直接接受首选更好。')
    values=z['results']
    changes=[values['Cplus_'+k]-values['C_'+k]for k in T]
    text.append('改用 C+ 后，EMA-R、定期、随机的 BA 分别变化 '+'、'.join(f'{x:+.3f}' for x in changes)+' 个百分点。')
    delta=z['results']['margin_gain']
    raw=mean(t['C_ema']-max(t['C_periodic'],t['C_random'])for t in votes)
    text.append(f"逐种子比较 EMA-R 与该种子内较强的时机对照，平均差从 {raw:+.3f} 变为 {raw+delta:+.3f} 个百分点，变化 {delta:+.3f}。")
    if z['results']['delta']>EPS and delta<=EPS:
        text.append('EMA-R 的绝对分数提高了，对较强时机对照的优势没有同步扩大。')
    return text
def cost_table(table):
    data=[a for a in read(DIR/'cost_summary.json')if not a['first'] and a['policy']=='C_ema']
    return table(['旧 C · EMA-R','实际申请','P3 置零','P3 减半','原始 P3','P3 加倍','仅改用 C+'],
            [[DATA[z['dataset']],z['n'],z['C_0'],z['C_half'],z['C'],z['C_double'],z['Cplus']]for z in data])
def example(records):
    # First differing EMA decision in the first pre-specified controlled condition, fixed order.
    sel=[e for e in records if e['source']=='product_fourier' and e['seed']==P['seeds'][0]and e['case']=='abrupt' and e['policy']=='Cplus_ema' and e['nth']==1]
    if not sel:return ''
    a=sel[0]
    r=a['fraction'];cap=a['budget']
    outcome='按新增规则通过' if a['rescued']else '按原规则通过'if a['C']else '未通过'
    return f"""<details><summary>数值示例　·　新种子 {a['seed']} 的第一次 EMA-R 申请</summary>
<p>controlled，product_fourier 突变，第 {a['step']} 步申请 {a['choice']}，第 {a['step']+100} 步确认。原 C 的余量为 {a['margin_C']:+.6f}，已包含 P3 = {a['P3']:.6f}。</p>
<p>两批扣除误差后的表征改善分别为 {100*a['rank']:.3f}% 和 {100*a['check']:.3f}%，取 r = {100*r:.3f}%。基线重构能量为 {a['energy']:.6f}，损失波动上限为 {a['se_null']:.6f}。</p>
<p>B = min({a['energy']*r:.6f}, {a['se_null']:.6f}) = {cap:.6f}。新余量 F+B 为 {a['margin_plus']:+.6f}，重构代价为 {a['mse_cost']:+.6f}，因此{outcome}。这里的 MSE 来自确认批，和上方两次切换后的在线平均 MSE 分开统计。</p></details>"""
