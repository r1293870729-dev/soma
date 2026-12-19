"""Offline audit page for the SOMA EMA-R timing and acceptance experiment."""
from evidence import R,PLAN,NETS,DOM,BASE,WORK,load,sha,csvfile,build,TIERS,MAIN,RULES
from penalty_check import comparison
from confirm import RUN,LOCK,sign,getlock,results
from pathlib import Path
from statistics import fmean
from html import escape
import time,math,sys,json,csv
NAMES={'controlled':'controlled','cifar':'CIFAR / CIFAR-C','dsprites':'dSprites','shapes3d':'Shapes3D'}
ARMS={'ema_R':'EMA-R','periodic':'定期','random':'随机'}
def tag(x):
 return '仅上升' if x.startswith('up') else '双向'
def wait(x):return int(x[2:] if x.startswith('up')else x[4:])
def lm(x):return f'{x:.9f}'.rstrip('0').rstrip('.')
def rule(x,l):return f'{tag(x)} · 等待 {wait(x)} 步 · λ = {lm(l)}'
def delta(v):return '<span class="'+('gain'if v>0 else 'loss'if v<0 else '')+'">'+f'{v:+.3f}'+'</span>'
def pct(v):return f'{v:.2f}%'
def tab(head,rows):
 return '<div class="overflow"><table><thead><tr>'+''.join('<th scope="col">'+h+'</th>'for h in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join((('<th scope="row">'+str(k)+'</th>') if i==0 else '<td>'+str(k)+'</td>')for i,k in enumerate(line))+'</tr>'for line in rows)+'</tbody></table></div>'
def detail(name,content):return '<details><summary>'+name+'</summary>'+content+'</details>'
def wd(v):return ' / '.join(map(str,v))
def stats(z):
 m=[];led=[];paired=[];test=[]
 for s in z['results']:
  sc=s['scores'];ds=NAMES[s['dataset']];b=sc['ema_R']['ba']
  ys=[sc[a]['ba']for a in NETS]
  m.append([ds,*[('<b>'+pct(y)+'</b>')if y==max(ys) else pct(y) for y in ys],delta(s['delta']),wd(s['wins']['periodic']),wd(s['wins']['random'])])
  for a in NETS:
   v=sc[a]
   led.append([ds,ARMS[a],str(v['k'])+' / '+str(v['n']),v['blocked'],f"{v['dim']:.2f}",v['updates'],f"{v['charge']:.7f}" if v['n'] else '—',f"{v['mse']:.6f}"])
  for index,seed in enumerate(s['seeds']):
   q=[sc[a]['ys'][index] for a in NETS]
   paired.append([ds,seed,*[pct(y)for y in q],delta(q[0]-q[1]),delta(q[0]-q[2])])
  if z['sample']=='fresh':
   for a in NETS[1:]:
    v=sign([x-y for x,y in zip(sc['ema_R']['ys'],sc[a]['ys'])])
    test.append([ds,ARMS[a],delta(v['avg']),wd([v['w'],v['t'],v['l']]),f"{v['p']:.6f}",'通过'if v['passes']else'未通过'])
 main=tab(['数据集','EMA-R','定期','随机','对较强对照 / 点','对定期 胜/平/负','对随机 胜/平/负'],m)
 if test:
  main+=tab(['数据集','对照','平均差 / 点','胜/平/负','单侧 p','预设要求'],test)
 main+=detail('对照每个种子的 BA',tab(['数据集','种子','EMA-R','定期','随机','对定期 / 点','对随机 / 点'],paired))
 main+=detail('核对申请、接受、平均末维和计算量',tab(['数据集','触发','接受 / 申请','正收益被拦','末维','额外更新','平均罚分','验证 MSE'],led)+'<p>按全部申请统计。正收益被拦指 0 &lt; G ≤ 罚分。每次两分支各预热 20 步，总计 40 次额外更新，只部署一支。更新次数相同，实际耗时和 FLOPs 可能因维度不同而不同。</p>')
 if z['sample']=='fresh' and any(v['dataset']=='controlled' for v in z['results']):main+=offline_timing()
 return main
def offline_timing():
 from statistics import median
 layouts=load(LOCK)['layouts']
 raw=[v for v in csv.DictReader((R/'decisions.csv').open(encoding='utf-8-sig'))if v['sample']=='fresh' and v['dataset']=='controlled']
 out=[];table=[];observed=[]
 for arm in NETS:
  rows=[v for v in raw if v['method']==arm]
  for seed in layouts:
   for f in PLAN['controlled']:
    assert [v['i'] for v in rows if v['seed']==seed and v['source']==f]==['1','2']
  for i in [1,2]:
   ev=[v for v in rows if int(v['i'])==i]
   diffs=[]
   for v in ev:
    ref=layouts[v['seed']][i-1]
    lag=int(v['t'])-ref
    diffs.append(lag)
    alarm_delay=int(v['alarm'])-ref if arm=='ema_R' else ''
    if arm=='ema_R':observed.append(alarm_delay)
    out.append(dict(source=v['source'],seed=v['seed'],arm=arm,index=i,change=ref,alarm=v['alarm'],alarm_delay=alarm_delay,request=v['t'],request_delta=lag,accepted=v['accepted']))
   table.append([ARMS[arm],i,f'{min(diffs):+d} 至 {max(diffs):+d}',f'{median(diffs):+g}',str(sum(int(v['accepted']) for v in ev))+' / '+str(len(ev))])
 csvfile('timing_check',out)
 return detail('为什么响应时刻更集中，BA 却未领先？',f'<p>以下是看完结果后补做的时间核对，没有用于选参。12 个新种子各有两种生成器。EMA-R 共确认 {len(observed)} 次，均在对应切换后 {min(observed)}–{max(observed)} 步，等待 100 步才申请。触发时间接近切换，不保证扩维能改善最终任务。</p>'+tab(['方式','第几次申请','相对切换范围 / 步','中位数 / 步','接受 / 申请'],table)+'<p>按申请序号与同序号切换相减。负数表示申请早于对应切换，不能算作提前预警。本表仅描述申请时刻，不是统一误报率的检测实验。<a href="timing_check.csv">查看时刻明细</a></p>')
def grid(payload):
 out=[];eligible=0
 for item in payload['screen']:
  key=rule(item['rule'],item['lam'])
  if item['state']=='qualified':eligible+=1
  s=item['scores']
  state={'qualified':'达到开发标准','pending':'待评','fails':'未达标'}[item['state']]
  if item['state']=='fails'and not all(v['k']>0 for v in s[-1]['scores'].values()):state='有组未扩维'
  if payload['win']and item['rule']==payload['win']['rule'] and item['tier']==payload['win']['tier']:state='<b>锁定复核</b>'
  out.append([key,*[delta(v['delta'])for v in s],*['—']*(4-len(s)),state])
 body=tab(['规则',*NAMES.values(),'开发判定'],out)
 return detail('查看全部 24 种组合 · '+str(eligible)+' 种达到开发标准',body+'<p>数值为 EMA-R 对两个对照中较高均值的差，单位为百分点。每档按 controlled、CIFAR、dSprites 和 Shapes3D 的顺序筛选。任一数据集未严格领先或有组未接受过编辑即停止该组合。横线表示未继续比较。</p>')
def comparison_table(rows):
 body=''
 for key,title in [('dev','3 个开发种子'),('used','12 个已用种子')]:
  rs=[v for v in rows if v['sample']==key]
  if not rs:continue
  b=[];n=sum(v['n']for v in rs);k=sum(v['changed']for v in rs)
  for ds in DOM:
   m=[v for v in rs if v['dataset']==ds]
   if not m:continue
   b.append([NAMES[ds],*[delta(v['delta'])for v in m],*[str(v['changed'])+' / '+str(v['n']) for v in m]])
  body+=f'<h3>{title} · {k} / {n} 条轨迹改变了验收决定</h3>'+tab(['数据集','EMA-R Δ','定期 Δ','随机 Δ','EMA-R 改变','定期改变','随机改变'],b)
 return body
def costs(l):
 rows=[]
 for ds,h in zip(DOM,[128,4096,8192,4096]):
  u=(math.log(6/5)+(3*h+2)*math.log(2048)/2)/2048
  rows.append([NAMES[ds],h,3*h+2,f'{u:.6f}',f'{l*u:.8f}'])
 return tab(['第 1 次 Grow','投影宽度 h','新增有效系数','单位成本 U','实际罚分'],rows)
def context(p,eff):
 chosen=p['win']
 primary=p['summary'][0];past=p['summary'][1]
 sel=next((x for x in p['summary']if x['sample']=='dev'and chosen and x['rule']==chosen['rule']and x['tier']==chosen['tier']),primary)
 fresh=next((x for x in p['summary']if x['sample']=='fresh'),None)
 verdict=p['conclusion']
 details=''
 if verdict and verdict['pass_all']:
  headline='锁定的 EMA-R 规则通过了四项复核'
  note='在本次四个数据集、两个对照和指定编辑器内，均值和配对胜率均达到了预设要求。'
 elif verdict:
  failed=NAMES[verdict['stop']]
  headline='开发组四项领先，独立复核未通过'
  note=f'在 {failed} 上，新种子的结果没有达到预设要求。无法据此声称 EMA-R 在四个数据集上都优于定期和随机。'
  untested='、'.join(NAMES[d]for d in DOM if d not in verdict['completed'])
  if untested:note+=' 按事先约定停止，'+untested+' 未做本轮新种子复核。'
 else:
  headline='正惩罚下有开发候选，独立复核尚未结束'
  note='开发排名参与了筛选，不能用它证明普遍优势。下方按完成的整组数据报告。'
 def sect(title,sub,data,style=''):
  return '<section class="'+style+'"><h2>'+title+'</h2><p>'+sub+'</p>'+data+'</section>'
 if fresh and fresh['results']:
  details+=sect('新种子复核 · 48101–48112',rule(fresh['rule'],fresh['lam'])+'。只测试开发阶段锁定的一套参数。下表按种子统计胜负，检验的是配对获胜倾向。',stats(fresh)+'<p class="foot">每项要求平均差为正，且排除平局后精确单侧符号检验 p ≤ 0.00625（0.05 / 8）。12 对无平局时至少赢 11 次。此要求较严格，未通过也不能据此认定两组等效或对照更好。</p>','fresh')
 else:
  details+=sect('新种子复核','筛选结束后仅复核一套配置。已完成 '+str(p['fresh_n'])+' 个来源与种子的三方配对。','')
 title='开发筛选 · 9001–9003'
 if not chosen:title='开发基准 · 9001–9003'
 details+=sect(title,rule(sel['rule'],sel['lam'])+'。三种方法每个数据集至少接受过一次编辑。粗体仅表示本组均值最高。',stats(sel)+grid(p))
 extra=stats(primary) if sel is not primary else ''
 if extra:extra=detail('同一规则在开发种子上的成绩',extra)
 if past['results']:
  details+=sect('旧种子复查 · 26301–26312','仅上升，等待 100 步，λ = 0.00016。此前看过这些种子的结果，本表用于诊断，不参与本次选择。',stats(past)+extra)
 pending=sum(y['state']=='pending'for y in p['screen'])
 count=sum(y['state']=='qualified'for y in p['screen'])
 spec=rule(sel['rule'],sel['lam'])
 testlabel='锁定规则' if chosen else '先验开发基准'
 return {'TITLE':headline,'VERDICT':note,'STAT':f'共 24 个开发组合，{count} 个达到筛选要求'+(f'，{pending} 个待评'if pending else ''),'RULE':testlabel+'　'+spec,'DETAILS':details,
         'COST':costs(sel['lam']),'LAMBDA':lm(sel['lam']),'WEIGHT':'1000'if sel['tier']=='one_stage'else'3000',
         'EFFECT':comparison_table(eff),'STAMP':time.strftime('%Y-%m-%d %H:%M'),'NROWS':str(p['count']),'NACTIONS':str(p['n_events']),
         'SIG':p['signature'][:14],'RETRAINED':str(p['retrained']),'REUSED':str(p['reused']),
         'FRESH':('<a href="../protocol/replication_lock.json">复核锁定记录</a>'if LOCK.is_file()else'')}
def main():
 data=build(True)
 if LOCK.is_file():
  lock=load(LOCK);assert lock==getlock()
  for ds,rep in data['proofs'].items():assert rep==results(ds,lock)
  if data['conclusion']:
   conclusion=data['conclusion']
   assert conclusion['lock']==sha(LOCK)
   assert conclusion['pass_all']==(len(data['proofs'])==4 and all(v['passed'] for v in data['proofs'].values()))
 eff=comparison()
 page=(WORK/'template.html').read_text()
 for key,val in context(data,eff).items():page=page.replace('@@'+key+'@@',val)
 assert '@@'not in page
 dest=R/'index.html';tmp=R/'index.html.part'
 tmp.write_text(page,encoding='utf-8');tmp.replace(dest)
 print(dest,flush=True)
if __name__=='__main__':main()
