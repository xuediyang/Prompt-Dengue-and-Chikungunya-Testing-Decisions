from pathlib import Path
import sys,unittest
import numpy as np
from scipy import sparse
from scipy.optimize import check_grad
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from transfer_core import objective,balanced_weights,fit_transfer,choose_threshold,predict

class TransferTests(unittest.TestCase):
    def test_gradient(self):
        rng=np.random.default_rng(8);x=sparse.csr_matrix(rng.normal(size=(40,4)));y=np.r_[np.ones(5),np.zeros(35)]
        prior=rng.normal(size=4);offset=rng.normal(size=40);theta=rng.normal(size=5);w=balanced_weights(y)
        args=(x,y,w,prior,offset,.01)
        err=check_grad(lambda t:objective(t,*args)[0],lambda t:objective(t,*args)[1],theta)
        self.assertLess(err,1e-6)
    def test_anchor_penalty(self):
        x=np.zeros((4,2));y=np.array([1,1,0,0]);prior=np.array([2.,-3.]);theta=np.r_[prior,0.]
        a,g=objective(theta,x,y,balanced_weights(y),prior,np.zeros(4),10.)
        np.testing.assert_allclose(g,0.,atol=1e-10)
        changed=theta.copy();changed[0]+=1
        self.assertAlmostEqual(objective(changed,x,y,balanced_weights(y),prior,np.zeros(4),10.)[0]-a,5.)
    def test_optimizer(self):
        x=np.array([[-2.],[-1.],[1.],[2.]]);y=np.array([0,0,1,1])
        m=fit_transfer(x,y,np.zeros(1),np.zeros(4),.01,0.)
        self.assertTrue(m['converged']);self.assertGreater(m['coef'][0],0.)
    def test_full_positive_denominator(self):
        y=np.ones(10,bool);gate=np.r_[np.ones(8,bool),np.zeros(2,bool)]
        th,ok=choose_threshold(y,np.ones(10),gate,np.zeros(10,bool))
        self.assertFalse(ok);self.assertEqual(predict(np.ones(10),gate,np.zeros(10,bool),th).sum(),8)
    def test_balancing(self):
        y=np.r_[np.ones(3),np.zeros(30)];w=balanced_weights(y)
        self.assertAlmostEqual(w[y==1].sum(),.5);self.assertAlmostEqual(w[y==0].sum(),.5)
if __name__=='__main__':unittest.main()
