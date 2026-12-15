import hospital as h
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
import warnings
import pandas as pd
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent
old=h.fit_algorithm
def stable(name,x,y):
 if name!='logistic_regression':return old(name,x,y)
 with warnings.catch_warnings():
  warnings.simplefilter("error",ConvergenceWarning)
  model=LogisticRegression(C=1.,class_weight='balanced',solver='lbfgs',max_iter=5000,tol=1e-8).fit(x,y)
  print("Converged:",model.n_iter_)
  return model
h.fit_algorithm=stable
h.O=O/'converged'
h.O.mkdir(exist_ok=True)
h.run()
