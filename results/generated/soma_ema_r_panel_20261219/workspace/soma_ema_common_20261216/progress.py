"""Read-only progress against completed files. No scores or labels needed."""
import time,sys,html
from audit_selected import *
def now():
 rows=[];complete=0;scored=0;detail=[]
 for ds,fs in dslist.items():
  subs=[];acts=0
  for stage,seeds in [('dev',p['seeds']),('check',p['confirm'])]:
   cases=[D/'core/results'/stage/f'{f}_{s}_d4' for s in seeds for f in fs]
   n=sum((z/'complete.json').exists()for z in cases);complete+=n
   for z in cases:
    done=(z/'complete.json').exists()
    k=load(z/'count.json')['N']if (z/'count.json').exists()else '—'
    if done:acts+=k
    status=[]
    for a in policies:
     if (z/('probe_'+a+'.json')).exists():status.append('已评分');scored+=1
     elif (z/(a+'.json')).exists():status.append('待评分')
     else:status.append('—')
    detail.append('<tr><td>'+z.name.replace('_d4','')+'</td><td>'+str(k)+'</td><td>'+'</td><td>'.join(status)+'</td></tr>')
   subs.append((n,len(cases)))
  n=sum(a for a,b in subs);m=sum(b for a,b in subs)
  name={'controlled':'controlled','dsprites':'dSprites','shapes3d':'Shapes3D','cifar':'CIFAR / CIFAR-C'}[ds]
  rows.append(f'<tr><td>{name}</td><td>{subs[0][0]}/{subs[0][1]}</td><td>{subs[1][0]}/{subs[1][1]}</td><td><progress max="{m}" value="{n}"></progress> {n}/{m}</td><td>{acts}</td></tr>')
 last=(D/'logs/natural_gpu.log').read_text().strip().splitlines()[-1]
 stamp=time.strftime('%m-%d %H:%M:%S')
 title='已全部完成'if complete==75 else f'已完成 {complete} / 75 组'
 link='<a href="index.html">查看统一参数核验结果</a>' if (R/'index.html').exists()else ''
 refresh=''if complete==75 else '<meta http-equiv="refresh" content="30">'
 page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">{refresh}<meta name="viewport" content="width=device-width,initial-scale=1"><title>SOMA 进度 · {complete}/75</title><style>body{{font:16px/1.7 -apple-system,BlinkMacSystemFont,'PingFang SC',sans-serif;background:#f3f7f8;color:#123647;margin:auto;max-width:1000px;padding:24px}}.box,header{{background:white;border:1px solid #d8e3e6;border-radius:16px;padding:18px 24px;margin:16px 0;overflow:auto}}header{{background:#12364a;color:white}}h1{{margin:0}}progress{{width:96px;accent-color:#0a9982}}header progress{{width:100%;height:20px}}table{{width:100%;white-space:nowrap;text-align:right;border-collapse:collapse}}td,th{{padding:9px;border-bottom:1px solid #e0e8eb}}td:first-child,th:first-child{{text-align:left}}summary,a{{color:#08786b;font-weight:bold;cursor:pointer}}small{{opacity:.85}}h2{{font-size:20px}}.log{{overflow-wrap:anywhere;font:13px Menlo,monospace;line-height:1.6}}</style><body>
 <header><small>SOMA · 无兜底，按 EMA-R 申请次数配对</small><h1>{title}　{100*complete/75:.1f}%</h1><progress max="75" value="{complete}"></progress><p>三条轨迹全部训练并完成探针评分，才计入一组。已评分 {scored}/225 条。</p><small>{stamp} 上海时间　{'运行中每 30 秒更新' if complete<75 else '队列已完成'}</small></header>
 <div class="box"><h2>四个数据集</h2><table><tr><th>数据集</th><th>开发</th><th>新种子复核</th><th>配对进度</th><th>每种方式申请总数</th></tr>{''.join(rows)}</table>
 <p>每组含 EMA-R、定期与随机。controlled 每种子有两种生成器，统计成绩时仍按种子配对。申请总数只统计已完成的组，包括拒绝的尝试。</p>
 <div class="log">最近一条 GPU 训练记录　{html.escape(last)}</div><p>固定两次扩维的统一参数对照已完成 75/75 组。{link}</p></div>
 <div class="box"><details><summary>展开 75 组的逐条状态</summary><table><tr><th>数据源和种子</th><th>次数 N</th><th>EMA-R</th><th>定期</th><th>随机</th></tr>{''.join(detail)}</table></details></div></body></html>"""
 out=R/'progress.html';tmp=out.with_suffix('.tmp');tmp.write_text(page);tmp.replace(out)
 return complete
if __name__=='__main__':
 while True:
  n=now()
  if n==75 or '--watch'not in sys.argv:break
  time.sleep(30)
 print('progress',n)

