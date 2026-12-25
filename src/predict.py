"""Score an annual NBI file with a saved category-decline model."""
from pathlib import Path
import argparse,math
import joblib,numpy as np,pandas as pd
from bridge_features import prepare_frame,logit
ROOT=Path(__file__).resolve().parent.parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--input',type=Path,required=True)
p.add_argument('--year',type=int,required=True)
p.add_argument('--model',choices=['logistic','random_forest'],default='logistic')
p.add_argument('--model-dir',type=Path,default=ROOT/'results'/'models')
p.add_argument('--capacity',type=float,default=.2)
p.add_argument('--output',type=Path,default=ROOT/'results'/'candidate_queue.csv')
a=p.parse_args()
if not 0<a.capacity<=1:p.error('--capacity must be greater than 0 and at most 1')
b=joblib.load(a.model_dir/(a.model+'.joblib'));x=prepare_frame(pd.read_csv(a.input,dtype=str),a.year)
s=b['model'].predict_proba(x[b['numeric']+b['categorical']])[:,1]
prob=b['calibrator'].predict_proba(logit(s))[:,1]
order=np.lexsort((x.hash.to_numpy(),-s));ranks=np.empty(len(x),int);ranks[order]=np.arange(1,len(x)+1)
z=x[['STRUCTURE_NUMBER_008','LOWEST_RATING','BRIDGE_CONDITION']].copy();z['inventory_year']=a.year;z['ranking_score']=s;z['calibrated_probability_unvalidated']=prob;z['rank']=ranks;z['selected']=ranks<=math.ceil(len(x)*a.capacity)
a.output.parent.mkdir(parents=True,exist_ok=True);z.sort_values('rank').to_csv(a.output,index=False)
print(f'Scored {len(z):,} records; selected {int(z.selected.sum()):,} under the {a.capacity:.0%} scenario. File: {a.output}')
print('Candidate list for research review. Annual outcomes and absolute probabilities require later validation.')
