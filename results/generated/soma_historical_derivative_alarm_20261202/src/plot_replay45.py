"""Descriptive primary comparison for the new45 cohort, without pooling history."""
from pathlib import Path
import json,os
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.mpl-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
S=json.loads((ROOT/'reports/replay45_summary.json').read_text())
keys=[('xi','level_upper'),('xi','rise_d1'),('xi_stage','rise_d1'),('pixel_mse','rise_d1')]
names=['单stage Ξ原值','单stage Ξ D1','stage-keyed Ξ D1','MSE D1'];colors=['#3e8ca7','#1761b1','#b38440','#16865e'];rr=[next(r for r in S['aggregate'] if r['metric']==m and r['transform']==tf and r['scope']=='all' and r['budget']==10 and r['H']==30) for m,tf in keys]
plt.rcParams.update({'font.family':'Arial Unicode MS','axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,3,figsize=(16,6.6));ys=np.arange(4)
for j,(field,title,scale) in enumerate([('hit_rate','30步内切换检出率',100),('stable_FAR','配对稳定流报警 / 千训练步',1),('one_to_one_precision','匹配报警精确率',100)]):
 v=[r[field]*scale for r in rr];ax=axs[j];ax.barh(ys,v,color=colors,height=.6);ax.set_yticks(ys,names if j==0 else ['']*4);ax.invert_yaxis();ax.set_title(title,pad=18);ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True);ax.set_xlim(0,100 if j==0 else max(v)*1.3);ax.set_xlabel('%' if j!=1 else '次 / 1000训练步')
 for i,(value,row) in enumerate(zip(v,rr)):
  text=f'{value:.2f}' if j else f"{row['hits']}/{row['events']} · {value:.1f}%";ax.text(value+(1 if j==0 else .15),i,text,va='center',fontsize=10)
fig.suptitle('最新45条同轨迹：单stage Ξ已接入原变化率报警规则',fontsize=20,y=.98);fig.subplots_adjust(left=.16,right=.98,top=.82,bottom=.25,wspace=.18)
fig.text(.02,.14,'90次切换，45条稳定对照；阈值仅用变化流S1的501–1000步，1001起连续监测、报警后冷却30步。',fontsize=11)
fig.text(.02,.09,'同一名义预算10/千步，不代表实际误报已匹配；Ξ只有18/45条件校准达标附近，MSE为45/45。',fontsize=11)
fig.text(.02,.04,'stage-keyed对照有阶段权限；这不是上页任务风险模型报警，也不与历史60条混算或宣称独立最终优势。',fontsize=10,color='#966336')
for ext in ['png','svg']:fig.savefig(ROOT/'reports/figures'/f'replay45_primary_derivative.{ext}',dpi=170,bbox_inches='tight',facecolor='white')
plt.close(fig);print('Rendered new45 primary comparison')
