from pathlib import Path
import importlib.util,unittest
import numpy as np
p=Path(__file__).with_name('06_paired_bootstrap.py')
spec=importlib.util.spec_from_file_location('paired',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class PairedBootstrapTests(unittest.TestCase):
    def test_holm(self):
        np.testing.assert_allclose(m.holm([.03,.001,.04]),[.06,.003,.06])
    def test_sufficient_statistics(self):
        groups=np.array([[3,1,2,1,1,1],[3,1,2,1,1,1],[5,0,1,2,0,0],[2,0,0,0,0,0]])
        patterns,counts=np.unique(groups,axis=0,return_counts=True)
        np.testing.assert_array_equal(counts@patterns,groups.sum(axis=0))
        # 对每一种抽4组的计数，压缩模式可重建同样的原始加权总量。
        draw=np.array([1,2,0,1]);selected=np.repeat(np.arange(4),draw)
        expected=groups[selected].sum(axis=0)
        weights=np.zeros(len(patterns),int)
        for i in selected:weights[np.flatnonzero((patterns==groups[i]).all(axis=1))[0]]+=1
        np.testing.assert_array_equal(weights@patterns,expected)
    def test_point_metrics(self):
        counts=np.array([1000,10]+[100,80,8,9]*4,dtype=float)
        v=m.calc(counts,1000)
        self.assertAlmostEqual(v[0],9/80-8/100)
        self.assertAlmostEqual(v[1],.1)
        self.assertAlmostEqual(v[2],-20/m.RAW_N*1000)
    def test_null_degenerate(self):
        r=m.inference(0.,np.zeros(5000))
        self.assertEqual(r['近似双侧P'],1.)
        self.assertEqual(r['95%CI下限'],0.)
    def test_sign_symmetric(self):
        rng=np.random.default_rng(5);x=rng.normal(.2,.05,5000)
        a=m.inference(.2,x);b=m.inference(-.2,-x)
        self.assertAlmostEqual(a['近似双侧P'],b['近似双侧P'])
        self.assertAlmostEqual(a['95%CI下限'],-b['95%CI上限'])
if __name__=='__main__':unittest.main()
