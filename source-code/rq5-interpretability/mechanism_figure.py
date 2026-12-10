from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

from paths import WORK as p
font= subprocess.check_output(['fc-match','-f','%{file}','Noto Sans CJK SC:lang=zh'],text=True).strip()
font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11})
f=pd.read_csv(p/'passband_control_groups.csv')
fig,(ax,bx)=plt.subplots(1,2,figsize=(11.2,4.2),layout='constrained',gridspec_kw={'width_ratios':[1.15,1]})
for width,color,style,title in [(50,'#a24c22','o-','50 GHz 光学通带'),(0,'#176e80','s--','理想全通')]:
    v=f.query('input_dBm==-91 and width_GHz==@width').sort_values('target_C')
    ax.plot(v.target_C,v.effect_pp,style,color=color,lw=2.2,ms=6,label=title)
ax.axhline(0,color='#444',lw=.9);ax.set_xticks(range(25,30));ax.set_xlabel('设定板温（°C）')
ax.set_ylabel('40 mA 的 BER 减 32 mA 的 BER（百分点）');ax.set_title('同一组设备调高偏置的后果');ax.legend(frameon=False,loc='upper left')
v=pd.read_csv(p/'where_BOLT_saves_bits.csv').query("factor=='direction40vs32'").set_index('group').loc[['32better','40better','unclear']]
bx.barh(range(3),v.net_bits_saved,color=['#a24c22','#176e80','#8b959b'],height=.52)
bx.set_yticks(range(3),[f'{label}\n{count} 个窗口' for label,count in zip(('32 mA 少错','40 mA 少错','方向未定'),v.windows)])
bx.invert_yaxis();bx.set_xlim(0,110000);bx.set_xticks([0,25000,50000,75000,100000],['0','2.5','5','7.5','10'])
bx.set_xlabel('BOLT 相对最强基线净少错的比特（万）');bx.set_title('原 1,250 个业务窗口的收益来源')
for i,n in enumerate(v.net_bits_saved):
    bx.text(n+1300,i,f'{n:,}',va='center',fontsize=10)
for a in (ax,bx):
    a.spines[['right','top']].set_visible(False);a.grid(axis='y' if a is ax else 'x',alpha=.16);a.set_axisbelow(True)
fig.savefig(p/'mechanism_and_errors.png',dpi=210,bbox_inches='tight')
