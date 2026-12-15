from pathlib import Path
import os,sys
import numpy as np,pandas as pd
O=Path(__file__).resolve().parent
R=O.parent
S=R/'04_score_and_parameter_transfer/intermediate'
H=R/'05_joint_and_domain_augmentation'
T=R/'06_local_tree_models'
sys.path[:0]=[str(R/'10_temporal_sensitivity'),str(H)]
from weighted_import import COMMON,FEATURES
def data():
 idx=np.load(S/'candidate_indices.npy')
 df=pd.read_parquet(COMMON/'共同评价数据.parquet',columns=FEATURES+['年龄','就诊月份','病种','双热阳性','建模候选','outer','patient_group']+[f'inner_{i}' for i in range(5)])
 assert np.array_equal(np.sort(idx),np.flatnonzero(df.建模候选)) and len(idx)==687661
 c=df.iloc[idx].reset_index(drop=True)
 c['流行季']=c.就诊月份.between(6,11).astype(int)
 c['scope']=c.就诊月份.between(7,11)&c[FEATURES[:3]].any(axis=1)
 assert c.scope.sum()==257383 and c.loc[c.scope,'双热阳性'].sum()==77
 return df,idx,c
def split(c,f,j):
 dev=c.outer.ne(f).to_numpy(bool)
 m=c[f'inner_{f}'].eq(j).to_numpy(bool)
 return (dev&~m,dev&m) if j<3 else (dev,~dev)
def file(kind,f,j):
 return O/'work'/f'{kind}_{f}_{j}.npz'
def save(path,**arrays):
 path.parent.mkdir(exist_ok=True)
 assert not path.exists()
 tmp=path.with_suffix('.partial.npz')
 np.savez(tmp,**arrays)
 tmp.rename(path)

