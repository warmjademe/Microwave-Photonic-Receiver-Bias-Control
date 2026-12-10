"""Create descriptive figures from the published CSV outputs of this exploration."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm
import subprocess

from paths import WORK as P
if __name__=='__main__':
    fontpath=subprocess.check_output(['fc-match','-f','%{file}','Noto Sans CJK SC:lang=zh'],text=True).strip()
    font_manager.fontManager.addfont(fontpath)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=fontpath).get_name(),'axes.unicode_minus':False,'font.size':10})
    s=pd.read_csv(P/'feature_summary.csv')
    s=s[(s.scheme=='within_device')&(~s.feature.isin(['waveform_pair','thermal_pair']))].sort_values('same_budget_change_pct',ascending=True)
    labels={'rf_GHz':'射频载频','board_read_C':'当前板温','current_mA':'调档前偏置','board_change_60s_K':'近 60 s 板温变化',
            'rss_ref_dBm':'参考天线输入功率','combined_W':'合路业务功率','scatter':'星座分散程度'}
    fig,(a,b)=plt.subplots(1,2,figsize=(10.4,4.0),layout='constrained',sharey=True)
    y=np.arange(len(s));a.barh(y,s.same_budget_change_pct,color='#237c83',height=.63)
    a.set_yticks(y,labels=[labels[k] for k in s.feature])
    a.set_xlabel('电流选档变化的窗口（%）');a.set_title('固定调档前的剩余预算')
    b.barh(y,s.extra_errors_per_million,color=np.where(s.extra_errors_per_million>=0,'#9c502c','#3c7698'),height=.63)
    b.axvline(0,color='0.25',linewidth=.8);b.set_xlabel('每百万业务比特的额外错比特数');b.set_title('从段首重新分配相同的总电流')
    for axis, values in [(a,s.same_budget_change_pct),(b,s.extra_errors_per_million)]:
        axis.spines[['top','right']].set_visible(False);axis.set_axisbelow(True);axis.grid(axis='x',alpha=.2)
        for i,v in enumerate(values):axis.annotate(f'{v:.1f}' if axis is a else f'{v:,.0f}',(v,i),xytext=(4 if v>=0 else -4,0),textcoords='offset points',va='center',ha='left' if v>=0 else 'right',fontsize=9)
        axis.margins(x=.22)
    fig.savefig(P/'input_sensitivity.png',dpi=220,bbox_inches='tight');plt.close(fig)
    regions=pd.read_csv(P/'physical_groups.csv').query("factor=='width_hold'").copy()
    regions[['width','h']]=regions['group'].str.split('/',expand=True).astype(int)
    values=regions.assign(delta=regions.ber40_pct-regions.ber32_pct).pivot(index='width',columns='h',values='delta')
    fig,ax=plt.subplots(figsize=(7.7,3.9),layout='constrained')
    lim=max(0.001,np.abs(values.to_numpy()).max())
    im=ax.imshow(values.to_numpy(),cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),aspect='auto')
    ax.set_yticks(range(4),['全通','50 GHz','75 GHz','100 GHz']);ax.set_xticks(range(4),[str(h)+' s' for h in values.columns])
    for i,w in enumerate(values.index):
        for j,h in enumerate(values.columns):
            v=values.loc[w,h];n=regions.query('width==@w & h==@h').windows.iloc[0]
            ax.text(j,i,f'{v:+.3f}\n({n} 窗)',ha='center',va='center',color='white' if abs(v)>.6*lim else '#161616',fontsize=9)
    ax.set_title('同窗配对比较：40 mA 的 BER 减去 32 mA 的 BER');ax.set_xlabel('偏置保持时长')
    fig.colorbar(im,ax=ax,label='BER 差值（百分点）');fig.savefig(P/'current_by_passband_hold.png',dpi=220,bbox_inches='tight')
