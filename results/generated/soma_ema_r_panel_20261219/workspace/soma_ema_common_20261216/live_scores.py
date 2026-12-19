"""Incremental view. A row requires three terminal model/probe records in every paired renderer."""
from report_selected import *
import time
def render():
 totals=0;data=[];effects=[]
 for kind in ('natural','fixed'):
  for split,seeds in [('check',p['confirm']),('dev',p['seeds'])]:
   for ds,fs in dslist.items():
    obs=[]
    for seed in seeds:
     pack=[]
     for fam in fs:
      base=D/'core/results'/split/f'{fam}_{seed}_d4'if kind=='natural'else D/'results'/split/'b0'/ds/f'{fam}_{seed}'
      marker=base/('complete.json'if kind=='natural'else'done.json')
      if not marker.exists():break
      meta=load(marker)
      for a in policies:
       if kind=='fixed':
        v=meta['arms']['up100'if a=='ema_R'else a]
        item=(a,v['BA'],2,2,10,80,None)
       else:
        q=base/('probe_'+a+'.json');assert sha(q)==meta['probes'][a]
        x=load(base/(a+'.json'));assert len(x['edits'])==meta['n']
        item=(a,load(q)['BA'],meta['n'],x['accepted'],x['final_dim'],40*meta['n'],x['ledger']['edit_seconds'])
       pack.append(item)
     if len(pack)==3*len(fs):obs+=pack
    if not obs:continue
    count=len(obs)//(3*len(fs))
    if kind=='natural':totals+=count*len(fs)
    vals=[]
    for a in policies:
     rows=[x for x in obs if x[0]==a]
     vals.append(fmean(q[1]for q in rows))
     if kind=='natural':effects.append((split,ds,methods[a],count,sum(q[2]for q in rows),sum(q[3]for q in rows),fmean(q[4]for q in rows),sum(q[5]for q in rows),sum(q[6]for q in rows),vals[-1]))
    data.append((kind,split,ds,count,len(seeds),vals))
 tb=lambda cols,rs:'<div class="scroll"><table><tr>'+''.join('<th>'+h+'</th>'for h in cols)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>'for v in r)+'</tr>'for r in rs)+'</table></div>'
 top=('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="60"><title>已完成的实验结果</title><style>body{margin:0 auto;max-width:1080px;padding:18px;font:16px/1.65 -apple-system,BlinkMacSystemFont,'PingFang SC',sans-serif;color:#153244;background:#f3f6f7}header,section{background:white;padding:20px 25px;border-radius:16px;margin:16px 0}header{background:#11344a;color:white}a{color:#008477;margin-right:20px}header a{color:#89e7ce}h1,h2{margin:0 0 7px;line-height:1.4}h1{font-size:28px}h2{font-size:21px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap;text-align:right}td,th{padding:10px;border-bottom:1px solid #deeaee}td:first-child,th:first-child{text-align:left}th{background:#e9f1f4}em{font-style:normal;color:#b24807}b{color:#006a5f}p{margin:8px 0}.scroll{overflow:auto}summary{cursor:pointer;color:#08786b}small{font-size:14px}</style><body>''')
 top+=f"""<header><h1>四数据集 · 已完成的配对结果</h1><p>无兜底 {totals}/75 组　·　固定两次 75/75 组　·　{time.strftime('%m-%d %H:%M')} 上海时间</p><a href="progress.html">进度明细</a><a href="../SETTINGS.md">公式与参数</a></header>"""
 for kind,split,name in [('natural','check','无兜底 · 12 个新种子复核'),('fixed','check','固定两次 · 12 个新种子复核'),('fixed','dev','固定两次 · 用来选参数的 3 个种子'),('natural','dev','无兜底 · 同一配置的 3 个开发种子')]:
  rows=[]
  for k,s,ds,n,total,vals in data:
   if (k,s)!=(kind,split):continue
   mark=f'{n}/{total}'if n==total else f'<em>进行中 {n}/{total}</em>'
   v=[f'<b>{x:.2f}%</b>'if x==max(vals) else f'{x:.2f}%'for x in vals]
   rows.append((title[ds],mark,*v,f'{vals[0]-max(vals[1:]):+.3f}'))
  note='由 EMA-R 的实际申请数决定两个对照的次数，验收要求 G &gt; 0，拒绝不补。' if kind=='natural' else '固定两次扩维，最终均为 10 维。CIFAR 的首次 EMA-R 检查由截止兜底完成。'
  top+='<section><h2>'+name+'</h2><p>'+note+'</p>'+tb(['数据集','已完成种子','EMA-R','定期','随机','相对更强对照 / 点'],rows)
  if kind=='natural':
   top+='<details><summary>展开申请、接受、最终维度与追加计算</summary>'+tb(['数据集','方式','申请','接受','平均末维','额外更新','检查秒数','BA'],[(title[ds],a,N,ok,f'{w:.2f}',extra,f'{t:.1f}',num(ba)) for s,ds,a,nn,N,ok,w,extra,t,ba in effects if s==split])+'</details>'
  top+='</section>'
 top+='<p>只统计三种方式全部完成且已评分的配对。controlled 先在同种子内平均两种生成器。高亮仅表示样本均值最高。每分钟更新一次。</p></body></html>'
 dest=R/'index.html'
 if not (R/'selected.json').exists():
  tmp=R/'scores.tmp';tmp.write_text(top);tmp.replace(dest)
 return totals
if __name__=='__main__':
 last=-1
 while True:
  n=render()
  if n!=last:print(time.strftime('%H:%M:%S'),n,flush=True);last=n
  if n==75 or (R/'selected.json').exists()or '--watch'not in sys.argv:break
  time.sleep(55)

