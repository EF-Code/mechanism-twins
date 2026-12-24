"""Optional NumPy measurement-protocol regressions."""
import unittest
try:
    import numpy as np
    from observability import fit_paired_bound,decision_masks
except ImportError:
    np=None

@unittest.skipIf(np is None,'optional NumPy numerical tests')
class ObservabilityTests(unittest.TestCase):
    def test_underpowered_survivors_abstain(self):
        m=np.zeros(128);t=np.ones(128);s=np.arange(128)<18
        b=fit_paired_bound(m,t,s);self.assertEqual(b.calibration_count,18);self.assertTrue(np.isinf(b.radius))
        result=decision_masks(np.array([0.,100.]),np.array([False,True]),b.radius)
        self.assertEqual(result['erased'].tolist(),[True,False]);self.assertEqual(result['indeterminate'].tolist(),[False,True])
    def test_conditional_mixture_counterexample(self):
        # All-example calibration can fail completely on this deterministic survivor stratum.
        m=np.zeros(2000);truth=np.zeros(2000);s=np.arange(2000)<50;truth[s]=10
        all_bound=fit_paired_bound(m,truth,np.ones(2000,dtype=bool));conditioned=fit_paired_bound(m,truth,s)
        self.assertEqual(all_bound.radius,1e-6);self.assertEqual(conditioned.radius,10)
    def test_invalid_erasure_rejected(self):
        with self.assertRaises(ValueError):decision_masks(np.array([1.]),np.array([False]),1.)
        with self.assertRaises(ValueError):fit_paired_bound(np.array([1e308]),np.array([-1e308]),np.array([True]))
    def test_three_way_decision_no_reference(self):
        r=decision_masks(np.array([0.,2.,-2.,.5,1.]),np.array([False,True,True,True,True]),1.)
        self.assertEqual(r['resolved_positive'].tolist(),[False,True,False,False,False]);self.assertEqual(r['resolved_negative'].tolist(),[False,False,True,False,False]);self.assertEqual(r['indeterminate'].tolist(),[False,False,False,True,True]);self.assertEqual(r['erased'].tolist(),[True,False,False,False,False])

if __name__=='__main__':unittest.main()
