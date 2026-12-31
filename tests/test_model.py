import unittest
import numpy as np
from app import COV, BASE, EQUAL, solve, stats, risk_contribution
class PortfolioTests(unittest.TestCase):
    def test_covariance(self):
        self.assertTrue(np.allclose(COV,COV.T))
        self.assertGreater(np.linalg.eigvalsh(COV).min(),0)
    def test_reported_results(self):
        self.assertAlmostEqual(stats(BASE)[1],.138748,places=4)
        self.assertAlmostEqual(stats(EQUAL)[1],.153387,places=4)
    def test_constraints(self):
        for a,cap,flg in [(3,.15,.1),(0,.12,0),(8,.2,.05)]:
            w=solve(a,cap,flg)
            self.assertAlmostEqual(w.sum(),1)
            self.assertGreaterEqual(w.min(),-1e-8)
            self.assertLessEqual(w.max(),cap+1e-8)
            self.assertLessEqual(w[7],flg+1e-8)
            self.assertAlmostEqual(risk_contribution(w).sum(),1)
    def test_app(self):
        from streamlit.testing.v1 import AppTest
        from pathlib import Path
        a=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=30).run()
        self.assertFalse(a.exception)
        a.slider[0].set_value(8.).run()
        self.assertFalse(a.exception)
