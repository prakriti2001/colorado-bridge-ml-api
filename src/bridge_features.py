"""Current-year transformations shared by training and saved-model inference."""
import hashlib
import numpy as np
import pandas as pd
NUMERIC=['LOWEST_RATING','DECK_COND_058','SUPERSTRUCTURE_COND_059','SUBSTRUCTURE_COND_060','CULVERT_COND_062','age','reconstruction_age','log_adt','PERCENT_ADT_TRUCK_109','STRUCTURE_LEN_MT_049','DECK_AREA','INSPECT_FREQ_MONTHS_091']
CATEGORICAL=['BRIDGE_CONDITION','HIGHWAY_DISTRICT_002','OWNER_022','FUNCTIONAL_CLASS_026','STRUCTURE_KIND_043A','STRUCTURE_TYPE_043B','WATERWAY_EVAL_071','SCOUR_CRITICAL_113']
def prepare_frame(raw,year):
 x=raw.copy()
 required=set(NUMERIC+CATEGORICAL+['STRUCTURE_NUMBER_008','YEAR_BUILT_027','YEAR_RECONSTRUCTED_106','ADT_029'])-{'age','reconstruction_age','log_adt'}
 missing=required-set(x.columns)
 if missing:raise ValueError('Missing required columns: '+', '.join(sorted(missing)))
 x['STRUCTURE_NUMBER_008']=x.STRUCTURE_NUMBER_008.astype('string').str.strip()
 if x.STRUCTURE_NUMBER_008.isna().any() or x.STRUCTURE_NUMBER_008.eq('').any():raise ValueError('Missing structure identifiers')
 if x.STRUCTURE_NUMBER_008.duplicated().any():raise ValueError('Duplicate structure identifiers within annual input')
 x['year']=int(year)
 for c in NUMERIC+['YEAR_BUILT_027','YEAR_RECONSTRUCTED_106','ADT_029']:
  if c in x:x[c]=pd.to_numeric(x[c],errors='coerce')
 x['age']=year-x.YEAR_BUILT_027.where(x.YEAR_BUILT_027.between(1800,year))
 x['reconstruction_age']=year-x.YEAR_RECONSTRUCTED_106.where(x.YEAR_RECONSTRUCTED_106.between(1800,year))
 x['log_adt']=np.log1p(x.ADT_029.clip(lower=0))
 for c in CATEGORICAL:x[c]=x[c].fillna('Missing').astype(str)
 x['hash']=x.STRUCTURE_NUMBER_008.map(lambda v:hashlib.sha256(v.encode()).hexdigest())
 return x

def logit(p):
 p=np.clip(p,1e-6,1-1e-6)
 return np.log(p/(1-p)).reshape(-1,1)
