"""Meaningful integration checks of source totals and saved-model inference."""
from pathlib import Path
import json,math,sys
import pandas as pd,numpy as np,joblib
from bridge_features import prepare_frame,logit
root=Path(__file__).resolve().parent.parent;r=root/'results'
s=json.loads((r/'analysis_summary.json').read_text())
assert s['data']['bridge_year_rows']==53524
assert s['data']['matched']==44252
assert s['data']['declines']==1275
assert s['data']['condition_disagreement']==0
q=pd.read_csv(r/'queue_metrics.csv');q=q[q.stage=='2024-2025 reserved evaluation']
for capacity,g in q.groupby('capacity'):
 assert g.reviewed.nunique()==1
 assert (g.captured<=g.reviewed).all()
 assert np.allclose(g.recall,g.captured/g.total_declines)
# Reload the saved model and reproduce retrospective calibrated scores independently.
b=joblib.load(r/'models'/'logistic.joblib')
x=prepare_frame(pd.read_csv(next((root/'data').glob('CO24*.csv')),dtype=str),2024)
old=pd.read_csv(r/'final_record_scores.csv',dtype={'STRUCTURE_NUMBER_008':str})
x=x.set_index('STRUCTURE_NUMBER_008').loc[old.STRUCTURE_NUMBER_008].reset_index()
raw=b['model'].predict_proba(x[b['numeric']+b['categorical']])[:,1]
pc=b['calibrator'].predict_proba(logit(raw))[:,1]
assert np.allclose(pc,old.score,atol=1e-12)
sel=np.lexsort((x.hash.to_numpy(),-raw))[:math.ceil(len(x)*.2)]
expected = int(q.loc[(q["method"]=="Logistic") & (q["capacity"]==0.2), "captured"].iloc[0])
actual = int(old.target.to_numpy()[sel].sum())
assert actual == expected, f"Reloaded model captured {actual}; results table reports {expected}"
assert int(old.loc[old.in_primary_queue, "target"].sum()) == expected
assert len(sel)==1783
for m in ['logistic','random_forest']:
 z=pd.read_csv(r/(m+'_2025_candidate_queue.csv'))
 assert len(z)==8990 and z['rank'].nunique()==8990
 assert z.in_20pct_scenario.sum()==1798
assert set(['logistic','random_forest']).issubset({x.stem for x in (r/'models').glob('*.joblib')})
print('PASS: source totals, equal queues, metric arithmetic, saved-model reload and 2025 scenario sizes')
