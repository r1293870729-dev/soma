"""Progress only, with no new-cohort score inspection before the planned end."""
from pathlib import Path
import time,datetime,sys,json,html
r=Path(__file__).resolve().parent
read=lambda f:json.loads(f.read_text())
plan=read(r/'plans/parents.json')
families=plan['families']
name=['controlled · 傅里叶乘积','controlled · 混合谐波','CIFAR / CIFAR-C','dSprites','Shapes3D']
def save(p,s):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(s,encoding='utf-8');tmp.replace(p)
def stats():
    z=[]
    for f,label in zip(families,name):
        base=r/'runs'
        c=base/f"{f}_{plan['cover']}"
        paths=[base/f'{f}_{s}'for s in plan['eval']]
        count=lambda fn:sum((p/fn).is_file() for p in paths)
        bar=sum(3000 if (p/'ready.json').exists()else read(p/'progress.json')['t']if(p/'progress.json').exists()else 0 for p in paths)
        z.append(dict(source=label,stage='已通过流程检查' if (c/'cover_v5.json').exists() else '检查中'if c.exists()else '排队',steps=bar,parents=count('ready.json'),checks=count('trial/complete.json'),scored=count('trial/score.json'),points=[3 if (p/'trial/score.json').exists()else 2 if (p/'trial/complete.json').exists()else 1 if (p/'ready.json').exists() else -1 if p.exists()else 0 for p in paths]))
    meta=read(r/'logs/job.json')if (r/'logs/job.json').exists()else None
    errors=[x.name for x in list((r/'logs').glob('*error.json'))+list((r/'logs').glob('*failure.json'))]
    done=sum(t['scored'] for t in z)
    matched=sum(all(u['points'][j]==3 for u in z)for j in range(12))
    total=sum(t['steps']for t in z);checks=sum(t['checks']for t in z);parents=sum(t['parents']for t in z)
    status='计算中' if done<60 else '评分完成，正在复算'
    if meta and (any(t['rc']not in [0,None]for t in meta['jobs'].values())or errors):status='有错误记录，待核查'
    elif meta and (time.time()-meta['updated']>130 and done<60):status='进程状态需核查'
    h=''.join('<tr><th>'+x['source']+'</th><td>'+x['stage']+'</td><td>'+str(x['parents'])+'/12</td><td>'+str(x['checks'])+'/12</td><td>'+str(x['scored'])+'/12</td></tr>'for x in z)
    rows=''
    for j,s in enumerate(plan['eval']):
        cells=[x['points'][j]for x in z]
        rows+='<tr><th>'+str(s)+'</th>'+''.join(f'<td class="s{v}">'+{-1:'训练中',0:'排队',1:'父轨迹就绪',2:'编辑已检查',3:'已评分'}[v]+'</td>'for v in cells)+'</tr>'
    now=time.strftime('%Y-%m-%d %H:%M:%S')
    mark={'time':now,'status':status,'parents':parents,'checks':checks,'scored':done,'seeds':matched,'steps':total,'errors':errors,'detail':z}
    if (r/'reports/finished.json').exists():
        assert done==60 and not errors and read(r/'reports/validation.json')['passed']
        mark['status']='已完成，复算通过'
        save(r/'reports/live.json',json.dumps(mark,ensure_ascii=False))
        return mark
    layout='''<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><meta http-equiv="refresh" content="60"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>V5-C · 12 个新增种子进度</title>
<style>body{font:15px/1.6 system-ui,sans-serif;color:#163044;background:#f6f8f8;margin:0;font-variant-numeric:tabular-nums}main{margin:auto;width:min(1000px,94%);padding:24px 0}h1{font-size:clamp(24px,4vw,35px);line-height:1.25;margin-bottom:12px}h2{font-size:18px;margin-bottom:8px}p{margin:6px 0 14px}small{color:#4f6878}section{background:white;padding:18px 24px;border-radius:12px;margin-bottom:16px;border:1px solid #dee7e9}b{color:#006e60}progress{accent-color:#087970;width:100%;height:16px}div{overflow:auto}table{font-size:14px;border-collapse:collapse;width:100%;text-align:center;white-space:nowrap}th,td{padding:7px 11px;border-bottom:1px solid #e2eaee}th:first-child{text-align:left;position:sticky;left:0;background:white}td.s3{background:#d8f1e7;color:#09654d}td.s1,td.s2{background:#eaf2fd;color:#124d8e}td.s-1{background:#fff3d9}td.s0{color:#788692}a{color:#0a5779}@media(max-width:540px){section{padding:10px}}</style></head>'''
    layout+=f'''<body><main><small>SOMA / V5-C　 ·　{status}　 ·　更新于 {now}</small><h1>同一验收规则，三种编辑时机</h1>
<p>新增 12 个训练种子　·　四个数据集　·　每条父轨迹 3000 步　·　每分钟自动刷新</p>
<section><h2>完成评分 <b>{done}/60</b> 条　·　完整配对 <b>{matched}/12</b> 个种子</h2><progress max="60" value="{done}"></progress>
<p>父轨迹完成 {parents}/60，编辑检查完成 {checks}/60，基础训练更新 {total:,}/180,000。五条稳定流另计。</p>
<div><table><thead><tr><th>数据来源</th><th>稳定流</th><th>父轨迹</th><th>编辑检查</th><th>探针评分</th></tr></thead><tbody>{h}</tbody></table></div>
<p>{html.escape('、'.join(errors))}</p></section>
<section><h2>各训练种子的进度</h2><div><table><thead><tr><th>种子</th><th>傅里叶乘积</th><th>混合谐波</th><th>CIFAR</th><th>dSprites</th><th>Shapes3D</th></tr></thead><tbody>{rows}</tbody></table></div></section>
<p>新增样本全部评分后再做配对检验。以切换后 500 步已出现任务的平均平衡准确率为比较指标。每条轨迹的定期、随机申请次数都与 EMA-R 匹配，拒绝照计。受控数据先平均两个生成器。</p>
<a href="../plans/timing_replication.json">冻结的复核方案</a></main></body></html>'''
    save(r/'reports/live.json',json.dumps(mark,ensure_ascii=False))
    save(r/'reports/index.html',layout)
    return mark
if __name__=='__main__':
    last=None
    while True:
        if (r/'reports/finished.json').exists():break
        d=stats()
        if (d['scored'],d['status'])!=last:print(d['time'],d['status'],d['scored'],d['parents'],d['seeds'],flush=True)
        last=(d['scored'],d['status'])
        if d['scored']==60 or '--watch' not in sys.argv:break
        time.sleep(36)
