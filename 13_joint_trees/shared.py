from pathlib import Path
import sys
O=Path(__file__).resolve().parent
R=O.parent
sys.path.insert(0,str(R/'11_calendar'))
from common import data,split,save,COMMON,T,H,S,np,pd
from compare import pick,blend
W=O/'internal'
W.mkdir(exist_ok=True)
source=R/'12_hospital_temporal/main'
def save_fold(kind,f,j,outputs):
 for v in outputs.values():
  assert np.isfinite(v).all()
 save(W/f'{kind}_{f}_{j}.npz',**outputs)
def splits(c):
 scope=c.scope.to_numpy(bool)
 for f in range(5):
  for j in range(4):
   tr,va=split(c,f,j)
   assert not (tr&va).any()
   yield f,j,tr,va&scope

