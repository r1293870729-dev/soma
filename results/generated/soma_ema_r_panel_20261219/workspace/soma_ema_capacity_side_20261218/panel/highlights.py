"""Build a self-contained, explicitly selective view, separate from the audit."""
from comparison import HERE,REC,DOMAINS,ARMS,read,obj,near,output
from statistics import fmean
import json
labels={'controlled':'controlled','cifar':'CIFAR / CIFAR-C','dsprites':'dSprites','shapes3d':'Shapes3D','all':'四数据集'}
def values(row):return [float(row[a])for a in ARMS]
def get_scores(rs,group,key='deficit'):
    return [float(next(r[key]for r in rs if r['dataset']==group and r['method']==a))for a in ARMS]
def publish():
    from protocol_audit import audit
    return render(audit())

def render(verified_audit):
    data={"audit":verified_audit};export=[]
    def add(section,metric,name,ds,vals,condition,note='',direction=1,tag='',**kwargs):
        margin=direction*vals[0]-max(direction*q for q in vals[1:])
        assert margin>1.e-9,(metric,ds,vals)
        data.setdefault(section,[]).append(dict(d=ds,title=name,z=vals,margin=margin,tag=tag,**kwargs))
        export.append({'精选说明':'事后筛选，仅展示 EMA-R 同时领先两项对照的汇总结果','指标':metric,'数据集或范围':name,'条件':condition,
            'EMA-R':vals[0],'定时':vals[1],'随机':vals[2],'有利差':margin,'备注':note})
    co=read(HERE/'terminal_comparison.csv')
    for code in ['dev','fixedDev']:
        for ds in DOMAINS:
            r,=[r for r in co if r['group']==code and r['dataset']==ds]
            assert r['seeds']=='3' and r['seed_first']=='9001' and r['seed_last']=='9003'
            text='P3 非零验收 / 0.00016 / 无兜底'if code=='dev'else'固定两次 Grow / 零惩罚 / 可到期兜底'
            add(code,'第 3000 步 BA %',labels[ds],ds,values(r),text+' / 开发 9001–9003','三个种子参与选参。'+('CIFAR 三次首次申请均为到期执行。'if code=='fixedDev'and ds=='cifar'else''),n=int(r['seeds']),k=int(r['strict_first']))
    vv=read(HERE.parent/'coverage.csv')
    for ds in DOMAINS:
        r,=[v for v in vv if v['dataset']==ds and v['group']=='old'and v['delay']=='0'and v['span']=='200'and v['horizon']=='200']
        add('coverage','前 200 步覆盖率 %',labels[ds],ds,values(r),'旧 26301–26312 / 确认后立即启用 200 步','回放启用时机，未改动训练轨迹。',n=int(r['seeds']),k=int(r['strict_wins']))
    assert sum(r['k'] for r in data['coverage'])==47
    q,=[r for r in read(HERE.parent/'temporary_summary.csv')if r['delay']=='0'and r['span']=='200']
    signs=obj(HERE.parent/'temporary_signs.json')['0_200']
    assert signs['both']==12
    add('temp','短期 BA %','controlled','controlled',values(q),'67101–67112 / 临时附加 8 维 / 立即启用 200 步','评估切换后第 100 步和 200 步，两个时点均处于 EMA-R 开启期。',k=12,n=12)
    tasks=[r for r in read(REC/'probe_windows.csv')if r['role']=='new_stage'and r['measure']=='BA']
    data['arrivalsTotal']=len(tasks)
    for r in tasks:
        if float(r['advantage'])<=1.e-9:continue
        ds=r['dataset']
        tag={'S2_shape':'S2 的形状','S3_orientation':'S3 的朝向','S3_class':'S3 的霜冻图像类别'}[r['task']]
        add('arrivals','新阶段任务平均 BA %',labels[ds]+' · '+tag,ds,values(r),'P3 旧 26301–26312 / 第 1 至 500 步','单项任务，事后探索。',k=int(r['strict']),n=int(r['N']))
    scores=read(REC/'by_dataset.csv')
    for ds in ['all']+DOMAINS:
        vals=get_scores(scores,ds)
        if vals[0]<min(vals[1:])-1.e-9:
            add('gap','旧任务平均缺口 ↓ 点','四数据集等权'if ds=='all'else labels[ds],ds,vals,'P3 旧 26301–26312 / 两次切换 / 0 至 500 步','先对任务逐项截去负缺口，四数据集总均值包括全部数据集。',direction=-1)
    slices=read(REC/'stage_average.csv')
    vals=[fmean(float(r['deficit'])for r in slices if r['stage']=='3' and r['method']==a)for a in ARMS]
    add('gap','旧任务平均缺口 ↓ 点','四数据集等权 · 仅 S2 → S3','S3',vals,'P3 旧 26301–26312 / 第二次切换 / 0 至 500 步','补充拆分。',direction=-1)
    rr=[r for r in read(HERE/'task_recovery_rates.csv')if r['threshold_pp']=='2'and r['enter_stage']=='all']
    for ds in ['all']+DOMAINS:
        ss=[next(r for r in rr if r['dataset']==ds and r['method']==a)for a in ARMS]
        if any(int(v['confirmed_drop'])==0 for v in ss):continue
        vals=[float(r['conditional_recovery_pct'])for r in ss]
        if vals[0]<=max(vals[1:])+1.e-9:continue
        nums=[int(r['recovered'])for r in ss];den=[int(r['confirmed_drop'])for r in ss]
        for i,u in enumerate(vals):near(u,100*nums[i]/den[i])
        add('rates','任务恢复率 %','四数据集合计'if ds=='all'else labels[ds],ds,vals,'P3 旧 26301–26312 / 两次切换 / 容差 2 点','成功恢复 / 持续下降，按触发顺序为 '+'、'.join(f'{x}/{y}'for x,y in zip(nums,den)),num=nums,den=den)
        if ds=='all':
            n=int(ss[0]['common_drop']);num=[int(r['recovered_on_common'])for r in ss]
            assert n==13 and num==[6,4,5]
            add('overlap','任务恢复率 %','三种触发都下降的同一批切换','common',[z*100/n for z in num],'P3 旧 26301–26312 / 容差 2 点','观察后子集，同一分母 13 次。',num=num,den=[n]*3)
    assert [x['d']for x in data['rates']]==['all','dsprites','shapes3d']
    assert len(data['arrivals'])==3
    output('EMA_R_highlights.csv',export)
    data['csv']=(HERE/'EMA_R_highlights.csv').read_text(encoding='utf-8-sig')
    layout=(HERE/'highlights.html').read_text()
    layout=layout.replace('%%RULE_STYLE%%',(HERE/'rules.css').read_text()).replace('%%RULE_BLOCK%%',(HERE/'rules.html').read_text())
    logic=(HERE/'highlights.js').read_text().replace('// INSERT-RULES',(HERE/'rules.js').read_text())
    page=layout.replace('%%LOGIC%%',logic).replace('%%DATA%%',json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c'))
    assert '%%'not in page
    path=HERE/'index.html'
    path.with_suffix('.tmp').write_text(page)
    path.with_suffix('.tmp').replace(path)
    from zipfile import ZipFile,ZIP_DEFLATED
    dest=HERE/'SOMA_EMA_R_highlights.zip'
    temp=dest.with_suffix('.tmp')
    files=['index.html','EMA_R_highlights.csv','EMA_R_protocols.csv']
    with ZipFile(temp,'w',compression=ZIP_DEFLATED,compresslevel=9)as z:
        for name in files:z.write(HERE/name,name)
    with ZipFile(temp)as z:
        assert z.testzip()is None and all(z.read(f)==(HERE/f).read_bytes()for f in files)
    temp.replace(dest)
    print('Selected aggregates:',len(export),'from',len(tasks),'arrival tasks and reviewed comparisons.')
if __name__=='__main__':publish()

