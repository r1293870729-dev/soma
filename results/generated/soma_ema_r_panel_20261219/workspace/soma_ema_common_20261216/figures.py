"""Generate shareable, high-resolution figures from the paired output. No image inputs."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from diagnostics import csv_rows
from audit_selected import load,R,dslist
import numpy as np
fonts=['/System/Library/Fonts/STHeiti Medium.ttc','/System/Library/Fonts/Supplemental/Arial Unicode.ttf','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']
font=next((fm.FontProperties(fname=x)for x in fonts if Path(x).exists()),None)
if font:fm.fontManager.addfont(font.get_file())
mpl.rcParams.update({'font.family':[font.get_name()]if font else ['sans-serif'],'axes.unicode_minus':False,'svg.fonttype':'path'})
ink='#143147';slate='#4D6476';light='#D9E4E7';a='#BB561D';b='#006F68';pale='#F0F5F5';accent='#4271AD'
labels=['controlled','CIFAR / CIFAR-C','dSprites','Shapes3D']
def label(fig,x,y,s,fs=13,c=ink,**opts):return fig.text(x,y,s,fontsize=fs,color=c,ha=opts.pop('ha','left'),va='center',**opts)
def hline(fig,y):fig.add_artist(Line2D([.043,.957],[y,y],lw=1,color=light,transform=fig.transFigure))
def finish(fig,stem):
 for ext in ['png','svg']:fig.savefig(R/(stem+'.'+ext),dpi=180,facecolor='white')
 plt.close(fig)
def margins():
 data=load(R/'selected.json')['summary']
 def score(ds,mode,split):
  v={x['arm']:x['BA']for x in data if x['dataset']==ds and x['mode']==mode and x['split']==split}
  return v['ema_R']-max(v['random'],v['periodic'])
 fig=plt.figure(figsize=(13.8,9))
 label(fig,.045,.946,'换成 12 个新种子后，EMA-R 还领先吗？',24)
 label(fig,.045,.890,'横轴为 EMA-R 的末步 BA 减去定期、随机中较高的均值（百分点）。在零线右侧，表示同时超过两者。',13,slate)
 hline(fig,.851)
 for mode,top,name,sub,limits,ticks in [('fixed',.802,'固定两次扩维','最终均为 10 维，允许到期兜底',(-.92,1.62),[-.8,-.4,0,.4,.8,1.2,1.6]),('natural',.414,'无兜底，按申请次数配对','各自通过验收才扩维，最终维度可不同',(-1,4.7),[-1,0,1,2,3,4])]:
  label(fig,.045,top,name,17)
  label(fig,.328,top,sub,12,slate)
  label(fig,.813,top,'开发 · 3',13,a,ha='center')
  label(fig,.920,top,'复核 · 12',13,b,ha='center')
  ax=fig.add_axes([.217,top-.264,.526,.225]);ax.set_ylim(-.5,3.5);ax.set_xlim(*limits)
  ax.set_xticks(ticks);ax.set_yticks([]);ax.tick_params(axis='x',length=0,colors=slate,labelsize=10,pad=7)
  for spine in ax.spines.values():spine.set_visible(False)
  for t in ticks:ax.axvline(t,lw=1.35 if t==0 else .72,c=('#607c89'if t==0 else light),zorder=0)
  for i,(ds,nm)in enumerate(zip(dslist,labels)):
   y=3-i;fy=top-.264+(y+.5)*.225/4
   d=score(ds,mode,'dev');v=score(ds,mode,'check')
   label(fig,.046,fy,nm,13)
   ax.plot([d,v],[y,y],color='#A5B6C0',lw=2,zorder=2,solid_capstyle='round')
   ax.plot(d,y,'o',ms=10,markerfacecolor='white',markeredgewidth=2,markeredgecolor=a,zorder=3)
   ax.plot(v,y,'o',ms=10,markerfacecolor=b,markeredgewidth=1,markeredgecolor='white',zorder=4)
   label(fig,.813,fy,f'{d:+.3f}',13,a,ha='center')
   label(fig,.92,fy,f'{v:+.3f}',13,b,ha='center')
 hline(fig,.458);hline(fig,.093)
 label(fig,.045,.060,'空心橙点为开发均值，实心绿点为复核均值。两图横轴刻度不同。固定组 CIFAR 首次检查全部由截止规则触发。',11,slate)
 label(fig,.045,.029,'开发期从 16 条规则中选择上升后等待 100 步的方案。复核沿用该设置。均值领先不代表具有统计上的稳定优势。',11,slate)
 finish(fig,'ema_replication')
def controlled():
 v=[x for x in csv_rows('matched_seeds')if x['split']=='check'and x['dataset']=='controlled']
 t=[x for x in csv_rows('task_results')if x['split']=='check'and x['dataset']=='controlled']
 diff=lambda name:float(next(x['ema_R']for x in t if x['task']==name and x['mode']=='fixed'))-float(next(x['ema_R']for x in t if x['task']==name and x['mode']=='natural'))
 tasks=['S1_theta','S2_theta','S2_phi','S3_theta','S3_phi','S3_branch'];labs=['S1  角度 θ','S2  角度 θ','S2  新角度 φ','S3  角度 θ','S3  新角度 φ','S3  局部分支']
 fig=plt.figure(figsize=(14,7.4))
 label(fig,.046,.931,'controlled  ·  相同检查时刻下，保留新增维度有何影响？',22)
 label(fig,.046,.863,'两组都由 EMA-R 决定检查时刻。纵向列出种子和任务，横轴为固定扩维减去按拟合收益验收的 BA（百分点）。',13,slate)
 hline(fig,.819);label(fig,.046,.766,'每个种子的差值',16);label(fig,.553,.766,'每项任务的平均差值',16)
 for k,(left,width,x,y) in enumerate([(.107,.347,[float(q['delta'])for q in v],[str(q['seed'])for q in v]),(.661,.284,[diff(n) for n in tasks],labs)]):
  ax=fig.add_axes([left,.211,width,.505]);loc=np.arange(len(y))
  ax.barh(loc,x,height=.52,color=[b if (k and j in [2,4])else ('#80A2B7' if k else accent)for j in loc])
  ax.set_yticks(loc,labels=y);ax.set_ylim(len(y)-.5,-.5);ax.set_xlim(0,4.09);ax.set_xticks([0,1,2,3,4])
  ax.set_axisbelow(True);ax.grid(axis='x',color=light,lw=.9)
  ax.tick_params(axis='both',labelsize=11,length=0,pad=7,colors=slate)
  for side in ax.spines.values():side.set_visible(False)
  for j,n in enumerate(x):ax.text(n+.045,j,f'{n:+.2f}' if abs(n)>.005 else f'{n:+.5f}',color=ink,fontsize=11,va='center')
 hline(fig,.137)
 label(fig,.046,.094,'每个种子先平均两种生成器。两组 48 个检查时刻完全相同，固定组扩维 48 次，收益验收组接受 15 次。',12,ink)
 label(fig,.046,.046,'第 3000 步平均 BA 相差 1.41 个百分点。这里比较两种保留规则，不能推断哪种触发方式更好。',12,slate)
 finish(fig,'controlled_acceptance')


def cifar():
 rows=csv_rows('cifar_windows')
 fig=plt.figure(figsize=(13.8,8.6))
 label(fig,.045,.948,'CIFAR 第一次切换时，EMA-R 往哪个方向走？',23)
 label(fig,.045,.893,'无兜底组的 12 个复核种子。竖虚线为数据切换，0 是新阶段第一步。两列纵轴刻度不同。',13,slate)
 hline(fig,.853)
 for i,(name,sub,color,rl,sl) in enumerate([('清晰图 → 运动模糊','下行',a,(-.72,.41),(-17,11)),('运动模糊 → 霜冻','上行',b,(-.54,2.28),(-9,62))]):
  data=[r for r in rows if int(r['switch'])==i+1]
  seeds=sorted({r['seed']for r in data})
  groups=[[r for r in data if r['seed']==seed]for seed in seeds]
  vals=np.array([[float(r['R'])for r in part]for part in groups])
  lo,hi=vals[:,:100].mean(),vals[:,100:].mean()
  assert vals.shape==(12,200)
  xpos=.088+.489*i
  label(fig,xpos,.807,f'第 {i+1} 次切换    {name}',17)
  label(fig,xpos,.761,f'前后 100 步均值    {lo:+.3f} → {hi:+.3f}    12 / 12 {sub}',12,color)
  for j,(limits,axis) in enumerate([(rl,'每步读数 R'),(sl,'上升分数 S')]):
   ax=fig.add_axes([xpos,.484-.312*j,.384,.24])
   for side in ax.spines.values():side.set_visible(False)
   ax.set_xlim(-100,100);ax.set_ylim(*limits)
   ax.set_xticks([-100,-50,0,50,100]);ax.tick_params(axis='both',length=0,pad=6,colors=slate,labelsize=11)
   ax.set_axisbelow(True);ax.grid(axis='y',color=light,lw=.8)
   ax.axvline(0,ls='--',color=slate,lw=1)
   ax.set_ylabel(axis,fontsize=12,labelpad=9,color=ink)
   if j==0:
    x=np.arange(-100,100)
    ax.fill_between(x,vals.min(axis=0),vals.max(axis=0),color=color,alpha=.13)
    ax.plot(x,vals.mean(axis=0),color=color,lw=1.9)
    ax.set_xticklabels([])
   else:
    for g in groups:
     v=[r for r in g if r['S']]
     ax.plot([int(r['rel']) for r in v],[float(r['S']) for r in v],color=color,lw=1.05,alpha=.55,marker='o',ms=2.5)
    h=float(data[0]['H'])
    ax.axhline(h,color=ink,ls=(0,(5,3)),lw=1.25)
    ax.text(-96,h+.025*(limits[1]-limits[0]),f'上升门槛 {h:.3f}',color=ink,va='bottom',fontsize=11,bbox=dict(facecolor='white',alpha=.9,edgecolor='none',pad=.8))
    ax.set_xlabel('相对切换步数',fontsize=12,color=slate,labelpad=6)
 hline(fig,.094)
 label(fig,.044,.062,'上排为逐步平均与种子最小至最大范围。下排每条线为一个种子，圆点是实际十步检查时刻的分数。',11,slate)
 label(fig,.044,.028,'每段取切换前 100 步与切换起 100 步。仅上升会确认报警，确认后还要等待 100 步才评估扩维。',11,slate)
 finish(fig,'cifar_signal_direction')
if __name__=='__main__':margins();controlled();cifar()
