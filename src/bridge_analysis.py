"""Train and evaluate Colorado bridge condition-category decline models."""
from pathlib import Path
import json, hashlib, math, argparse, sys
import joblib
from bridge_features import prepare_frame, NUMERIC, CATEGORICAL, logit
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
ROOT=Path(__file__).resolve().parent.parent
parser=argparse.ArgumentParser(description='Train and evaluate Colorado bridge category-decline models')
parser.add_argument('--data-dir',type=Path,default=ROOT/'data')
parser.add_argument('--output-dir',type=Path,default=ROOT/'results')
args=parser.parse_args()
OUT=args.output_dir.resolve();OUT.mkdir(parents=True,exist_ok=True)
MODEL_DIR=OUT/'models';MODEL_DIR.mkdir(exist_ok=True)
nums=NUMERIC;cats=CATEGORICAL
# Lock before loading outcomes: no tuning on the final year. 20% is the primary queue.
spec={'numeric':nums,'categorical':cats,'training':'2020-2021 through 2022-2023','validation_and_sigmoid_calibration':'2023-2024','reserved_evaluation':'2024-2025','primary_capacity':.2,'logistic':'L2 C=1 balanced max_iter=3000','random_forest':'300 trees min_samples_leaf=20 max_features=sqrt balanced_subsample seed=692','tie_break':'SHA256 structure ID ascending','baseline':'training decline rate by current lowest rating, with fixed hash tie break','caveat':'2024-2025 outcomes previously explored; original Week4 code unavailable'}
(OUT/'model_specification.json').write_text(json.dumps(spec,indent=2))
d={}
for year in range(2020,2026):
 paths=list(args.data_dir.glob(f'CO{str(year)[2:]}*.csv'))
 if len(paths)!=1:raise ValueError(f'Expected one CO{str(year)[2:]} CSV in {args.data_dir}; found {len(paths)}')
 x=prepare_frame(pd.read_csv(paths[0],dtype=str),year)
 d[year]=x
co=[]
for year in range(2020,2025):
 x=d[year].merge(d[year+1][['STRUCTURE_NUMBER_008','BRIDGE_CONDITION','LOWEST_RATING']],on='STRUCTURE_NUMBER_008',suffixes=('','_next'),validate='one_to_one')
 order={'G':2,'F':1,'P':0};a=x.BRIDGE_CONDITION.map(order);b=x.BRIDGE_CONDITION_next.map(order);assert a.notna().all() and b.notna().all()
 x['target']=(b<a).astype(int);x['rating_decline']=(x.LOWEST_RATING_next<x.LOWEST_RATING).astype(int);x['hash']=x.STRUCTURE_NUMBER_008.map(lambda v:hashlib.sha256(v.encode()).hexdigest());co.append(x)
allx=pd.concat(co,ignore_index=True)
annual=allx.groupby('year').agg(records=('target','size'),declines=('target','sum'),rating_declines=('rating_decline','sum'));annual['decline_rate']=annual.declines/annual.records;annual.to_csv(OUT/'annual_transitions.csv')
train=allx[allx.year<=2022];val=allx[allx.year==2023];test=allx[allx.year==2024]
def fit(x):
 pre=ColumnTransformer([('num',Pipeline([('fill',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),nums),('cat',OneHotEncoder(handle_unknown='ignore'),cats)])
 lr=Pipeline([('pre',pre),('model',LogisticRegression(C=1,class_weight='balanced',max_iter=3000,random_state=692))]);lr.fit(x[nums+cats],x.target)
 pre2=ColumnTransformer([('num',SimpleImputer(strategy='median',add_indicator=True),nums),('cat',OneHotEncoder(handle_unknown='ignore'),cats)])
 rf=Pipeline([('pre',pre2),('model',RandomForestClassifier(n_estimators=300,min_samples_leaf=20,max_features='sqrt',class_weight='balanced_subsample',random_state=692,n_jobs=-1))]);rf.fit(x[nums+cats],x.target)
 return lr,rf
lr,rf=fit(train)
pv=lr.predict_proba(val[nums+cats])[:,1];cal=LogisticRegression(C=1e6,max_iter=1000).fit(logit(pv),val.target)
rate=train.groupby('LOWEST_RATING').target.mean();metrics=[];summary={}
def evaluate(x,stage,lr,rf,cal=None):
 scores={'Logistic':lr.predict_proba(x[nums+cats])[:,1],'Random forest':rf.predict_proba(x[nums+cats])[:,1],'Rating baseline':x.LOWEST_RATING.map(rate).fillna(train.target.mean()).to_numpy()}
 for method,p in scores.items():
  order=np.lexsort((x.hash.to_numpy(),-p))
  for capacity in [.05,.1,.2]:
   k=math.ceil(len(x)*capacity);sel=order[:k];tp=int(x.target.to_numpy()[sel].sum());metrics.append({'stage':stage,'method':method,'capacity':capacity,'reviewed':k,'captured':tp,'total_declines':int(x.target.sum()),'recall':tp/x.target.sum(),'precision':tp/k,'rating_declines_captured':int(x.rating_decline.to_numpy()[sel].sum())})
  summary[stage+' '+method]={'auc':roc_auc_score(x.target,p),'ap':average_precision_score(x.target,p),'brier':brier_score_loss(x.target,p)}
 if cal is not None:
  raw=scores['Logistic'];pc=cal.predict_proba(logit(raw))[:,1];summary[stage+' calibration']={'raw_mean':float(raw.mean()),'calibrated_mean':float(pc.mean()),'observed':float(x.target.mean()),'raw_brier':brier_score_loss(x.target,raw),'calibrated_brier':brier_score_loss(x.target,pc),'constant_training_brier':brier_score_loss(x.target,np.repeat(train.target.mean(),len(x))),'slope':float(cal.coef_[0,0])}
  groups=pd.qcut(pc,5,duplicates='drop');pd.DataFrame({'group':groups,'predicted':pc,'observed':x.target.to_numpy()}).groupby('group',observed=True).agg(n=('observed','size'),mean_prediction=('predicted','mean'),observed_rate=('observed','mean')).to_csv(OUT/'calibration_bins.csv')
  z=x[['STRUCTURE_NUMBER_008','LOWEST_RATING','BRIDGE_CONDITION','BRIDGE_CONDITION_next','target','rating_decline','hash']].copy();z['score']=pc
  ix=np.lexsort((x.hash.to_numpy(),-raw));selected=np.zeros(len(x),bool);selected[ix[:math.ceil(len(x)*.2)]]=True;z['in_primary_queue']=selected
  z.groupby(['LOWEST_RATING','in_primary_queue']).agg(records=('target','size'),declines=('target','sum')).to_csv(OUT/'error_groups.csv');z.drop(columns='hash').to_csv(OUT/'final_record_scores.csv',index=False)
  # Paired bootstrap of capture difference for the fixed queues, conditional on this evaluation cohort.
  picks={}
  for m in ['Logistic','Rating baseline']:
   mask=np.zeros(len(x),int);mask[np.lexsort((x.hash.to_numpy(),-scores[m]))[:math.ceil(len(x)*.2)]]=1;picks[m]=mask
  delta=(picks['Logistic']-picks['Rating baseline'])*x.target.to_numpy();rng=np.random.default_rng(692);boots=np.array([delta[rng.integers(0,len(x),len(x))].sum() for _ in range(2000)])
  summary['paired_capture_difference_20pct']={'difference':int(delta.sum()),'bootstrap95':np.quantile(boots,[.025,.975]).tolist(),'meaning':'conditional fixed-list case bootstrap; excludes model and year-to-year uncertainty'}
 return scores
evaluate(val,'2023-2024 reconstructed validation',lr,rf)
final_scores=evaluate(test,'2024-2025 reserved evaluation',lr,rf,cal)
# Complete probability, error, sensitivity and inference outputs without final-year tuning.
pvr=rf.predict_proba(val[nums+cats])[:,1]
rfcal=LogisticRegression(C=1e6,max_iter=1000).fit(logit(pvr),val.target)
cal_rows=[]
for method,model,calibrator in [('Logistic',lr,cal),('Random forest',rf,rfcal)]:
 raw=final_scores[method];pc=calibrator.predict_proba(logit(raw))[:,1]
 cal_rows.append({'method':method,'raw_brier':brier_score_loss(test.target,raw),'calibrated_brier':brier_score_loss(test.target,pc),'mean_predicted':pc.mean(),'observed':test.target.mean(),'calibration_slope':calibrator.coef_[0,0]})
 q=pd.DataFrame({'score':pc,'actual':test.target.to_numpy()});q['group']=pd.qcut(q.score,5,duplicates='drop')
 q.groupby('group',observed=True).agg(records=('actual','size'),predicted=('score','mean'),observed=('actual','mean')).to_csv(OUT/(method.lower().replace(' ','_')+'_calibration_bins.csv'))
 bundle={'model':model,'calibrator':calibrator,'numeric':nums,'categorical':cats,'trained_through_transition':2022,'calibrated_transition':2023,'target':'next-year category decline','capacity':.2,'source_specification':spec}
 joblib.dump(bundle,MODEL_DIR/(method.lower().replace(' ','_')+'.joblib'))
 scores2025=model.predict_proba(d[2025][nums+cats])[:,1];prob2025=calibrator.predict_proba(logit(scores2025))[:,1]
 order=np.lexsort((d[2025].hash.to_numpy(),-scores2025));ranks=np.empty(len(order),int);ranks[order]=np.arange(1,len(order)+1)
 future=d[2025][['STRUCTURE_NUMBER_008','LOWEST_RATING','BRIDGE_CONDITION']].copy();future['inventory_year']=2025;future['ranking_score']=scores2025;future['calibrated_probability_unvalidated']=prob2025;future['rank']=ranks;future['in_20pct_scenario']=ranks<=math.ceil(len(future)*.2)
 future.sort_values('rank').to_csv(OUT/(method.lower().replace(' ','_')+'_2025_candidate_queue.csv'),index=False)
pd.DataFrame(cal_rows).to_csv(OUT/'probability_diagnostics.csv',index=False)
summary['forest_calibration']=dict(cal_rows[1])
# Training coefficients describe the fitted model, not causes.
pd.DataFrame({'encoded_feature':lr.named_steps['pre'].get_feature_names_out(),'coefficient':lr.named_steps['model'].coef_[0]}).assign(absolute=lambda x:x.coefficient.abs()).sort_values('absolute',ascending=False).to_csv(OUT/'logistic_coefficients.csv',index=False)
pd.DataFrame({'encoded_feature':rf.named_steps['pre'].get_feature_names_out(),'impurity_importance':rf.named_steps['model'].feature_importances_}).sort_values('impurity_importance',ascending=False).to_csv(OUT/'forest_training_importance.csv',index=False)
# Group diagnostics for the fixed primary queue, with denominators retained.
k=math.ceil(len(test)*.2);mask=np.zeros(len(test),bool);mask[np.lexsort((test.hash.to_numpy(),-final_scores['Logistic']))[:k]]=True
z=test.copy();z['selected']=mask;z['captured']=z.target*z.selected
rows=[]
for field in ['HIGHWAY_DISTRICT_002','OWNER_022','STRUCTURE_KIND_043A','BRIDGE_CONDITION']:
 for group,g in z.groupby(field):
  rows.append({'field':field,'group':group,'records':len(g),'reviewed':int(g.selected.sum()),'declines':int(g.target.sum()),'captured':int(g.captured.sum()),'recall':g.captured.sum()/g.target.sum() if g.target.sum() else np.nan,'precision':g.captured.sum()/g.selected.sum() if g.selected.sum() else np.nan})
pd.DataFrame(rows).to_csv(OUT/'subgroup_diagnostics.csv',index=False)
pd.concat([x[nums].isna().mean().rename(y) for y,x in d.items()],axis=1).to_csv(OUT/'numeric_missingness_by_year.csv')
# Supplementary baseline and target sensitivity checks.
base_rows=[]
for name,score in [('Oldest first',test.age.fillna(train.age.median()).to_numpy()),('Lowest condition first',-test.LOWEST_RATING.to_numpy())]:
 order=np.lexsort((test.hash.to_numpy(),-score))
 for cap in [.05,.1,.2]:
  kk=math.ceil(len(test)*cap);tp=int(test.target.to_numpy()[order[:kk]].sum());base_rows.append({'method':name,'capacity':cap,'reviewed':kk,'captured':tp,'recall':tp/test.target.sum(),'precision':tp/kk})
pd.DataFrame(base_rows).to_csv(OUT/'supplementary_baselines.csv',index=False)
summary['no_change_baseline']={'accuracy':float(1-test.target.mean()),'decline_recall':0.0,'note':'Predict no category decline for every record; accuracy is misleading for a rare outcome'}
alt=Pipeline([('pre',ColumnTransformer([('num',Pipeline([('fill',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),nums),('cat',OneHotEncoder(handle_unknown='ignore'),cats)])),('model',LogisticRegression(C=1,class_weight='balanced',max_iter=3000,random_state=692))])
alt.fit(train[nums+cats],train.rating_decline);pa=alt.predict_proba(test[nums+cats])[:,1];ix=np.lexsort((test.hash.to_numpy(),-pa));tp=int(test.rating_decline.to_numpy()[ix[:k]].sum())
summary['separately_trained_rating_decline_model']={'reviewed':k,'captured':tp,'rating_declines':int(test.rating_decline.sum()),'recall':tp/test.rating_decline.sum(),'note':'Fixed sensitivity specification; no tuning; weighted scores not calibrated'}
joblib.dump({'model':alt,'numeric':nums,'categorical':cats,'target':'next-year lowest-rating decrease'},MODEL_DIR/'rating_decline_sensitivity.joblib')
(OUT/'data_audit.json').write_text(json.dumps({'annual_unique_ids':True,'years':list(d),'all_records_current_predictors_only':True,'same_inspection_date_share_final':float((d[2024][['STRUCTURE_NUMBER_008','DATE_OF_INSPECT_090']].merge(d[2025][['STRUCTURE_NUMBER_008','DATE_OF_INSPECT_090']],on='STRUCTURE_NUMBER_008',suffixes=('_t','_next')).eval('DATE_OF_INSPECT_090_t == DATE_OF_INSPECT_090_next')).mean())},indent=2))

# Earlier rolling checks train strictly on older cohorts; first cohort has no prior training cohort.
for yr in [2021,2022]:
 tr=allx[allx.year<yr];x=allx[allx.year==yr];ll,rr=fit(tr);rate=tr.groupby('LOWEST_RATING').target.mean();evaluate(x,f'{yr}-{yr+1} rolling check',ll,rr)
pd.DataFrame(metrics).to_csv(OUT/'queue_metrics.csv',index=False)
r7=allx.LOWEST_RATING.eq(7);summary['data']={'bridge_year_rows':sum(len(x) for x in d.values()),'matched':len(allx),'declines':int(allx.target.sum()),'rating7_records':int(r7.sum()),'rating7_declines':int(allx.loc[r7,'target'].sum()),'rating_declines':int(allx.rating_decline.sum()),'rows_by_year':{y:len(x) for y,x in d.items()},'unique_structures':allx.STRUCTURE_NUMBER_008.nunique(),'condition_disagreement':int(sum((np.where(x.LOWEST_RATING>=7,'G',np.where(x.LOWEST_RATING>=5,'F','P'))!=x.BRIDGE_CONDITION).sum() for x in d.values()))}
summary['sensitivity_final']={'rating_declines':int(test.rating_decline.sum()),'category_declines':int(test.target.sum())}
(OUT/'analysis_summary.json').write_text(json.dumps(summary,indent=2));print(f'Completed analysis. Results: {OUT}');print(pd.DataFrame(cal_rows).to_string(index=False));print(json.dumps(summary['separately_trained_rating_decline_model'],indent=2))
