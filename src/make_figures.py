from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
R=Path(__file__).resolve().parent.parent/'results';F=R/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False})
q=pd.read_csv(R/'queue_metrics.csv');t=q[q.stage=='2024-2025 reserved evaluation']
fig,ax=plt.subplots(figsize=(8,5))
for name,g in t.groupby('method'):
 ax.plot(g.capacity*100,g.recall*100,marker='o',label=name)
ax.set(xlabel='Annual records reviewed (%)',ylabel='Category declines captured (%)',ylim=(0,100),xticks=[5,10,20],title='Reserved 2024–2025 evaluation');ax.legend();fig.tight_layout();fig.savefig(F/'capture_by_capacity.png',dpi=180);plt.close(fig)
a=pd.read_csv(R/'annual_transitions.csv');fig,ax=plt.subplots(figsize=(8,5));ax.bar(a.year.astype(str)+'–'+(a.year+1).astype(str),a.decline_rate*100,color='#284f72');ax.set(xlabel='Transition cohort',ylabel='Recorded category decline rate (%)',ylim=(0,5));fig.tight_layout();fig.savefig(F/'annual_decline_rate.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,5));ax.plot([0,.15],[0,.15],color='gray',linestyle='--',label='Perfect agreement')
for name in ['logistic','random_forest']:
 b=pd.read_csv(R/(name+'_calibration_bins.csv'));ax.plot(b.predicted,b.observed,marker='o',label=name.replace('_',' ').title())
ax.set(xlabel='Mean calibrated prediction',ylabel='Observed category decline rate',xlim=(0,.15),ylim=(0,.15));ax.legend();fig.tight_layout();fig.savefig(F/'calibration_comparison.png',dpi=180);plt.close(fig)
primary=t[(t.method=="Logistic") & (t.capacity==0.2)].iloc[0]
fig,ax=plt.subplots(figsize=(7,5));ax.bar(['Category decline','Any lowest-rating decrease'],[primary.captured / primary.total_declines * 100, primary.rating_declines_captured / 725 * 100],color=['#284f72','#777']);ax.set(ylabel='Events captured by the same 20% logistic queue (%)',ylim=(0,100));fig.tight_layout();fig.savefig(F/'outcome_sensitivity.png',dpi=180);plt.close(fig)
print('Created four evidence figures')
