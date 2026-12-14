"""Standalone scientific figures from saved analysis. No source assets changed."""
from pathlib import Path
import json,os
os.environ.setdefault("MPLCONFIGDIR",str(Path(__file__).resolve().parents[1]/".mpl-cache"))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze import transform,array
R=Path(__file__).resolve().parents[1];F=R/'reports/figures';S=json.loads((R/'reports/summary.json').read_text())
plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
def row(mid,tr,scope='all'):
 return next(r for r in S['aggregate'] if (r['metric'],r['transform'],r['budget'],r['H'],r['scope'])==(mid,tr,10,30,scope))
def save(fig,name):
 fig.savefig(F/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(F/(name+'.svg'),bbox_inches='tight');plt.close(fig)
items=[('xi','level_upper','历史Ξ原值','#ae293d'),('xi','rise_d1','历史Ξ上升导数 D1','#c6293a'),('pixel_mse','rise_d1','MSE上升导数 D1','#16845b'),('lambda_max','rise_d1','最大特征值上升导数 D1','#2364b0'),('xi','abs_d1','历史Ξ绝对导数 |D1|','#dd8190'),('pixel_mse','abs_d1','MSE绝对导数 |D1|','#6cb29b')]
fig,axs=plt.subplots(1,3,figsize=(16,6.7));y=np.arange(len(items));colors=[x[3] for x in items]
for ax in axs:ax.set_axisbelow(True);ax.grid(axis='x',color='#e4e8ec');ax.invert_yaxis();ax.set_yticks(y)
for j,(field,scope,title,xlabel) in enumerate([('hit_rate','all','检出率：全部60条件 / 120次切换','30步窗口命中率（越高越好）'),('capped_delay_mean','all','延迟：漏报按30步计入','截断平均延迟 / 步（越低越好）'),('stable_FAR','images','误报：配对45图像稳定流','输入未切换时报警 / 千训练步（越低越好）')]):
 vals=[row(m,t,scope)[field] for m,t,_,_ in items];axs[j].barh(y,vals,color=colors,height=.64);axs[j].set_title(title,pad=18,fontsize=12);axs[j].set_xlabel(xlabel);axs[j].set_yticklabels([x[2] for x in items] if j==0 else ['']*len(items))
 for i,v in enumerate(vals):
  rr=row(items[i][0],items[i][1],scope);label=f"{rr['hits']}/{rr['events']}" if field=='hit_rate' else f'{v:.2f}';axs[j].text(v+(max(vals) or 1)*.015,i,label,va='center',fontsize=10)
 axs[j].set_xlim(0,1.24 if j==0 else max(vals)*1.22)
fig.suptitle('历史Ξ导数报警：命中更多，不代表报警更快或误报更少',fontsize=20,y=.99)
fig.subplots_adjust(top=.84,bottom=.22,left=.15,wspace=.2)
fig.text(.02,.11,'计算前约定的开发口径：S1第501–1000步定阈；预算10次/千步；1001起连续监测；冷却30步；切换后30步为命中窗口。',fontsize=10)
fig.text(.02,.07,'全部条件保留，包括校准目标不可达者。Ξ仅31/60条件达到目标附近；稳定覆盖期的实际误报没有匹配，不能作公平优越性证明。',fontsize=10,color='#a3293a')
fig.text(.02,.03,'历史Ξ带真实stage参考路由；这是已查看归档的探索分析。输入切换响应不等同于探针退化的提前预警。',fontsize=10)
save(fig,'primary_speed_and_false_alarms')
# Separate dataset view: no undocumented winner selection, all three primary methods retained.
fig,axs=plt.subplots(2,2,figsize=(14,9));names={'controlled':'controlled','dsprites':'dSprites','shapes3d':'Shapes3D','cifar':'CIFAR / CIFAR-C'}
for ax,ds in zip(axs.flat,names):
 methods=[('xi','历史Ξ','#c6293a'),('pixel_mse','MSE','#16845b'),('lambda_max','最大特征值','#2364b0')];rs=[row(m,'rise_d1',ds) for m,_,_ in methods]
 ax.barh(np.arange(3),[r['capped_delay_mean'] for r in rs],color=[x[2] for x in methods],height=.6);ax.invert_yaxis();ax.set_xlim(0,33);ax.set_yticks(range(3),[m[1]+' D1' for m in methods]);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True);ax.set_xlabel('截断延迟 / 步（漏报=30）');ax.set_title(names[ds]+'：同一输入切换目标',fontsize=14,pad=12)
 for i,r in enumerate(rs):
  far='NA：缺配对稳定流' if r['stable_FAR'] is None else f"稳定报警 {r['stable_FAR']:.2f}/千步"
  ax.text(.5,i,f"{r['hits']}/{r['events']}命中 · {far}",fontsize=9,va='center',color='#142c3d',bbox={'facecolor':'white','alpha':.8,'edgecolor':'none','pad':1.5})
fig.suptitle('一阶上升导数：不同数据集的取舍不同',fontsize=20,y=.99);fig.tight_layout(rect=(0,.07,1,.95));fig.text(.03,.025,'相同名义校准预算≠相同实测误报；没有独立最终检验。每个数据集15个父条件、30次切换，事件不是独立样本。',fontsize=11)
save(fig,'dataset_derivative_comparison')
# Within-Xi comparison, include all predeclared derivative forms.
trs=['rise_d1','abs_d1','rise_d5','abs_d5','rise_d10','abs_d10'];labels=['D1','|D1|','D5','|D5|','D10','|D10|'];fig,ax=plt.subplots(figsize=(12,5.7));left=np.zeros(len(trs))
for key,lab,col in [('earlier_or_saved_miss','更早 / 补获漏报','#219567'),('tie','截断延迟相同','#9aaabb'),('later_or_new_miss','更慢 / 新增漏报','#c94342')]:
 v=np.array([S['xi_vs_own_level'][t][key] for t in trs]);ax.barh(labels,v,left=left,color=col,label=lab)
 for i,x in enumerate(v):
  if x:ax.text(left[i]+x/2,i,str(x),ha='center',va='center',color='white' if key!='tie' else '#132a3d')
 left+=v
ax.invert_yaxis();ax.set_xlim(0,120);ax.set_xlabel('120次历史切换；以Ξ原值报警作同事件对照');ax.set_title('加导数后，历史Ξ是否更快？',fontsize=19,pad=22);ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,-.28),frameon=False);fig.subplots_adjust(bottom=.28,left=.1,top=.84);fig.text(.1,.02,'比较使用含漏报惩罚的延迟；相同包含两者都漏报。不是120次独立重复，未计算独立样本显著性。',fontsize=10)
save(fig,'xi_derivative_vs_level')
# Default case predetermined to match prior archive viewer, not selected for performance.
name='dsprites_z4_seed10';b=json.loads((R/'data'/f'{name}.json').read_text());t=np.arange(1,3001);fig,axs=plt.subplots(4,2,figsize=(16,11),sharex='col')
for j,cut in enumerate([1000,2000]):
 rg=(t>=cut-30)&(t<=cut+30);tau=cut+1
 for i,mid in enumerate(['xi','pixel_mse']):
  ax=axs[i+1,j];m=b['models'][mid+'::rise_d1'];a=transform(array(b['raw'][mid]),'rise_d1',m['center']);h=m['fits']['10']['threshold'];times=b['alarms'][mid+'::rise_d1::10'];col='#c6293a' if mid=='xi' else '#16845b'
  ax.plot(t[rg],a[rg],'.-',color=col,lw=1,ms=3,label=('历史Ξ' if mid=='xi' else 'MSE')+' D1');ax.plot(t[rg],np.where(t[rg]>=1001,h,np.nan),'--',color='#777',lw=1,label='501–1000步冻结阈值')
  flags=[v for v in times if cut-30<=v<=cut+30];ax.scatter(flags,[a[v-1] for v in flags],marker='v',s=55,color='#202e3a',label='实际报警');ax.set_ylabel('评分原值\n单位各异');ax.legend(loc='upper right',fontsize=9)
 axs[0,j].plot(t[rg],array(b['raw']['xi'])[rg],'.-',color='#c6293a',ms=3,lw=1,label='历史Ξ原值');axs[0,j].set_ylabel('历史Ξ');axs[0,j].set_title(f'{cut} → {tau} 切换前后各30步',fontsize=14);axs[0,j].legend(fontsize=9)
 for mid,y in b['probes'].items():
  meta=b['probe_methods'][mid];axs[3,j].plot(t[rg],array(y)[rg],'.-',color=meta['color'],ms=3,label=meta['label'].split(' · ')[0])
 axs[3,j].set_ylabel('真实BA任务均值\n未归一化');axs[3,j].set_xlabel('日志步 t（更新前评估）');axs[3,j].legend(fontsize=9)
 for ax in axs[:,j]:ax.axvline(tau,color='#687c8e',ls=':',lw=1);ax.grid(alpha=.2);ax.set_xlim(cut-30,cut+30)
fig.suptitle('默认案例 dSprites · z4 · seed10：原值、导数、报警与探针',fontsize=20,y=.99);fig.tight_layout(rect=(0,.07,1,.96));fig.text(.025,.02,'案例沿用原面板默认条件，未按结果挑选。每一点来自真实日志；导数仅向后差分。探针为S1任务BA均值，稳定流与变化流模型不同。',fontsize=10)
save(fig,'case_dsprites_z4_seed10')
print('Created four PNG and four SVG figures.')
