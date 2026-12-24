"""Build a local report from completed groups. Never used by the training pipeline."""
from pathlib import Path
import sys,json,time,hashlib,contextlib,io,os,fcntl
from statistics import fmean
import summarize_new as S,verify_analysis as verify,analysis_wait as A
from render import render,diff,BA,NAMES
from clocks import ROOT,edges
R=S.R
def write(name,value):S.put(R/name,value)
def json_out(name,x):write(name,json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2))
def read(p):return S.read(ROOT/p)
def fresh_state():
    queue=read('logs/queue.json')
    now=time.time()
    active=[];rows=[]
    for f in S.PLAN['sources']:
        g=[ROOT/'runs'/f'{f}_{s}'for s in S.PLAN['seeds']]
        rows.append(dict(f=f,device='CPU' if f in S.PLAN['sources'][:2]else 'MPS',**{k:sum((h/(file+'.json')).exists() for h in g)for k,file in zip(('ready','trained','scored'),('ready','trained','complete'))}))
    for step,label in [('parent','父模型训练'),('trial','编辑重放'),('probe','探针评分')]:
        for lane in ('cpu','gpu'):
            st=read('logs/'+step+'_'+lane+'.json')
            if st.get('status')!='running':continue
            f,s=st['group'].rsplit('_',1)
            pr=read('runs/'+st['group']+'/'+step+'_progress.json')
            msg='正在载入'
            if pr:
                k=NAMES.get(pr['case'],'保存中')
                msg=k+' · '+str(pr['done'] if step=='parent'else pr['count'])+' / '+str(pr['total'])+(' 步' if step=='parent' else ' 个快照')
            active.append([label,NAMES[f],s,msg])
    failures=[f.stem for f in (ROOT/'logs').glob('*.failed')]
    return dict(stamp=int(now),time=time.strftime('%Y-%m-%d %H:%M:%S %Z'),active=active,groups=rows,failed=failures,queue=queue,**{k:sum(x[k]for x in rows)for k in ('ready','trained','scored')})
def verdict(d):
    if not d['interval']:return '完整种子尚未全部配齐，暂不作显著性判断。'
    y=d['interval']
    if y['low']>0 and y['p']<.05:return '这批独立种子支持等待 50 步取得更高的平均 BA。仍需区分次数和时机的影响。'
    if y['high']<0 and y['p']<.05:return '这批独立种子支持等待 100 步取得更高的平均 BA。'
    return '证据不足以确定哪一种等待稳定领先。'
def markdown(v,x):
    n=x['n']
    lines=['# EMA-R 最少等待 50 步与 100 步的独立复核','',f"{v['time']}　{v['state']}。父轨迹组 {v['ready']}/60，重放 {v['trained']}/60，探针 {v['scored']}/60，完整种子 {n}/12。",'','[打开本地面板](index.html)　[冻结方案](../plan.json)　[一致性检查](audit.txt)','']
    if n:
        q=x['mean']
        lines += ['## 跨数据集主比较','',f"只汇总完整的 {n} 个种子。50 步 {BA(q['ema50'])}，100 步 {BA(q['ema100'])}，不编辑 {BA(q['plain'])}。配对差值 {diff(q['delta'])} 个百分点。种子胜 / 平 / 负为 "+' / '.join(map(str,x['wtl']))+'。','']
        if x['interval']:
            a=x['interval']
            lines += [f"整种子重抽样 95% 区间 [{a['low']:+.4f}, {a['high']:+.4f}] 个百分点。双侧配对符号翻转检验 p = {a['p']:.5f}。",'']
        lines += [v['verdict'],'','| 等待 | 对定期 | 对随机 | 对预设定期 | 对预设随机 | 对同预热原结构 |','|---|---:|---:|---:|---:|---:|']
        for w in ('50','100'):
            lines.append('| '+w+' 步 | '+' | '.join(diff(q[k]) for k in ('gap'+w+'_period'+w,'gap'+w+'_random'+w,'gap'+w+'_period_live','gap'+w+'_random_live','vs_warm'+w))+' |')
        lines+=['','|时机|申请|验收|窗内生效|两臂预热步数|','|---|---:|---:|---:|---:|']
        for r in x['counts']:lines.append(f"|{NAMES[r['clock']]}|{r['N']}|{r['approved']}|{r['deployed']}|{r['warm_steps']}|")
        lines+=['','[按种子主比较](primary_by_seed.csv)　[按次数分解](timing_breakdown.csv)　[时长敏感性](horizons.csv)','']
    if x['cells']:
        lines+=['## 各条件已配齐的结果','', '|数据集|变化|种子数|无编辑|50 步|100 步|差值 / 点|胜 / 平 / 负|','|---|---|---:|---:|---:|---:|---:|---:|']
        for r in x['cells']:
            lines.append(f"|{NAMES[r['dataset']]}|{NAMES[r['case']]}|{r['n']}|{BA(r['plain'])}|{BA(r['ema50'])}|{BA(r['ema100'])}|{diff(r['delta'])}|{r['wins']} / {r['ties']} / {r['losses']}|")
        lines+=['','[逐数据集与种子](paired_by_seed.csv)　[逐任务](per_task.csv)　[全部窗](events.csv)','']
    if 'extra' in x:
        ext=x['extra'];a=ext['scope']['all'];im=ext['scope']['images']
        lines+=['## 补充检查','',f"先在每个种子内等权合并八个条件，再比较 50 步与配平定期、随机。{a['beats_both']}/12 个种子中 50 步同时超过两种对照。此次数与 50 步对 100 步的胜率分别计算。",'',
        f"只看三个图像集时，50 步与 100 步的平均差为 {diff(im['delta'])} 个百分点，{im['wins']} 胜 {im['ties']} 平 {im['losses']} 负。该事后分组没有证明图像任务存在稳定优势。",'',
        f"两档均申请的 {ext['both']} 个窗口中，50 步有 {ext['lag_wtl'][0]} 次更早申请，时间差中位数为 {ext['lag_median']:.0f} 步。不同的申请时刻也可能改变验收和受益时长。",'',
        f"NumPy 岭回归运算产生数值警告，{ext['qr_count']} 次独立 QR 复核中最大误差为 {ext['qr_max']:.3g}，最靠近验收阈值的表征余量绝对值为 {ext['min_margin']:.3g}。",'',
        '[分数据集对照](scope_summary.csv)　[逐种子对照](scope_by_seed.csv)','']
    lines+=['## 如何读','', '用同一无编辑模型逐窗独立回放。初始共享 4 维、私有 4 维，Grow 仅增加一维共享变量。每次报警最少等待 50 或 100 步，随后梯度资格和 P3 验收规则相同。验收另等 100 步。无申请、申请被拒都保留。','',
    '主比较是切换后 500 步内 11 个实测点的已出现任务平均 BA，等权平均切换、生成器、变化速度与数据集。新旧种子不混合，每个完整新种子提供一个配对差。配平时钟只使用总申请数和共同梯度合格时刻。预设日历可在线运行，实际编辑效果用独立分叉计分。50 步和 100 步版本可能申请不同次数。','',
    '图像沿用已固定的开发样本池。12 个新种子检验训练及切换时间变化，未开放最终测试。结果不能直接推广为连续多次编辑的长期收益。']
    return '\n'.join(lines)+'\n'
def make():
    gate=(ROOT/'logs'/'reports.lock').open('a')
    fcntl.flock(gate,fcntl.LOCK_EX)
    v=fresh_state()
    old=read('reports/progress.json')
    codehash=hashlib.sha256(b''.join((ROOT/p).read_bytes()for p in ('summarize_new.py','report.py','analysis_wait.py','render.py','verify_analysis.py','evidence.py'))).hexdigest()
    v['codehash']=codehash
    if old.get('scored')==v['scored'] and old.get('ready')==v['ready'] and old.get('codehash')==codehash and (R/'analysis.json').exists()and v['scored']!=60 and '--rebuild'not in sys.argv:
        d=read('reports/analysis.json')
    else:
        data=S.stats();d=A.analysis(data)
        audit=io.StringIO()
        if d['n']==12 and '--final'not in sys.argv:sys.argv.append('--final')
        with contextlib.redirect_stdout(audit):verify.check()
        if d['n']==12:
            from evidence import extra
            ext=extra(d);d['extra']=ext
            audit.write(f"unique snapshots {ext['snapshots']}, base updates {ext['base_updates']}, replay updates {ext['branch_updates']}\n")
            audit.write(f"QR checks {ext['qr_count']}, maximum absolute difference {ext['qr_max']:.5g}, minimum distance to representation cutoff {ext['min_margin']:.5g}\n")
        write('audit.txt',audit.getvalue())
        json_out('analysis.json',d)
    v['complete']=d['n']==12 and not v['failed']
    v['verdict']=verdict(d)
    v['state']='已完成并通过复核' if v['complete'] else ('有异常，待复核' if v['failed']or v['queue'].get('status')=='incomplete' else '运行中')
    v['links']=[p.name for p in R.iterdir() if p.is_file()]+['../plan.json','STATUS.md']
    write('STATUS.md',markdown(v,d))
    write('index.html',render(v,d))
    json_out('progress.json',v)
    print(v['time'],v['ready'],v['trained'],v['scored'],d['n'],v['state'])
if __name__=='__main__':make()
