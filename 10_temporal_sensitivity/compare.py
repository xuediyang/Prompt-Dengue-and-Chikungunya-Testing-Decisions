import numpy as np
def pick(dev,test,y,n,tie):
 k=int(np.ceil(.9*n-1e-10))
 pos=np.sort(dev[y])
 h=pos[-k] if len(pos)>=k else -np.inf
 return (int((dev>=h).sum()),tie),test>=h,float(h)
def blend(x,l,y,n,weights=(0,.25,.5,.75,1)):
 def rank(pair):
  a=np.sort(pair[0])
  return [np.searchsorted(a,s,side='right')/len(a) for s in pair]
 rx,rl=rank(x),rank(l)
 choices=[]
 for w in weights:
  s=x if w==0 else l if w==1 else [(1-w)*u+w*v for u,v in zip(rx,rl)]
  choices.append(pick(*s,y,n,w))
 return min(choices,key=lambda a:a[0])
def evaluate(x,lr,y,n):
 alpha=min(lr,key=lambda a:pick(*lr[a],y,n,a)[0])
 return dict(XGB=(0,pick(*x,y,n,0)),LR0=(0,pick(*lr[0],y,n,1)),joint=(alpha,pick(*lr[alpha],y,n,1)),blend0=(0,blend(x,lr[0],y,n)),transfer=(alpha,blend(x,lr[alpha],y,n)))

