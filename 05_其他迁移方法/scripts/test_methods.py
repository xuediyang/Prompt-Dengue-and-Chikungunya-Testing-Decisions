from pathlib import Path
import sys,unittest
import numpy as np
from scipy import sparse
from scipy.optimize import check_grad
from scipy.special import expit
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from new_methods import augment,effective_target,fit_one,implicit_objective,fit_implicit,balanced_weights

class MethodTests(unittest.TestCase):
    def test_joint_transform(self):
        a=sparse.csr_matrix([[1.,2.]]);b=sparse.csr_matrix([[3.,4.]])
        np.testing.assert_array_equal(augment(a,b,'joint').toarray(),[[1,2,100],[3,4,100]])
    def test_feda_transform(self):
        a=sparse.csr_matrix([[1.,2.]]);b=sparse.csr_matrix([[3.,4.]])
        x=augment(a,b,'feda');np.testing.assert_array_equal(x.toarray(),[[1,2,1,2,0,0,100,0],[3,4,0,0,3,4,0,100]])
        coef=np.arange(8,dtype=float);beta,bias=effective_target(coef,2,'feda')
        self.assertAlmostEqual(float((x@coef)[1]),float((b@beta)[0])+bias)
    def test_no_source_fit(self):
        a=sparse.csr_matrix([[-2.],[-1.],[1.],[2.]]);y=np.array([0,0,1,1]);mat=augment(a,a,'joint')
        m=fit_one(mat,a,y,y,np.ones(4,bool),'joint',0.)
        self.assertEqual(m['source_training_n'],0);self.assertGreater(m['target_coef'][0],0)
    def test_implicit_gradient_and_loss(self):
        rng=np.random.default_rng(3);xs=sparse.csr_matrix(rng.normal(size=(8,3)));xt=sparse.csr_matrix(rng.normal(size=(10,3)))
        ys=np.array([1,1,0,0,0,0,0,0]);yt=np.r_[np.ones(3),np.zeros(7)]
        for kind in ['joint','feda']:
            theta=rng.normal(size=4 if kind=='joint' else 11);ws=balanced_weights(ys)*.3;wt=balanced_weights(yt)*.7;penalty=.01
            args=(xs,xt,ys,yt,ws,wt,kind,penalty)
            error=check_grad(lambda t:implicit_objective(t,*args)[0],lambda t:implicit_objective(t,*args)[1],theta)
            self.assertLess(error,1e-6)
            explicit=theta.copy()
            if kind=='joint':explicit[-1]/=100
            else:explicit[-2:]/=100
            z=augment(xs,xt,kind)@explicit;labels=np.r_[ys,yt];weights=np.r_[ws,wt]
            native=np.dot(weights,np.logaddexp(0,z)-labels*z)+.5*penalty*np.dot(explicit,explicit)
            self.assertAlmostEqual(implicit_objective(theta,*args)[0],native,places=12)
    def test_native_implicit_predictions(self):
        x=sparse.csr_matrix([[-2.],[-1.],[1.],[2.]]);y=np.array([0,0,1,1]);tr=np.ones(4,bool)
        for kind,param in [('joint',.5),('feda',.001)]:
            a=fit_one(augment(x,x,kind),x,y,y,tr,kind,param);b=fit_implicit(x,x,y,y,tr,kind,param)
            np.testing.assert_allclose(expit(x@a['target_coef']+a['target_intercept']),expit(x@b['target_coef']+b['target_intercept']),atol=.002)
if __name__=='__main__':unittest.main()
