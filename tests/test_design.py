import unittest

import numpy as np

from slfrank import design_paulynomials, design_rf


class TestDesignRF(unittest.TestCase):
    def test_pdhg_rejects_zero_iterations(self):
        with self.assertRaisesRegex(ValueError, 'max_iter must be positive'):
            design_rf(n=16, max_iter=0, verbose=False)

    def test_pdhg_warns_when_realized_profile_misses_target(self):
        with self.assertWarnsRegex(RuntimeWarning, 'exceeds sampled profile'):
            pulse = design_rf(n=16, max_iter=1, verbose=False)
        self.assertEqual(pulse.shape, (16,))

    def test_cvxpy_reports_infeasibility_before_rank_diagnostic(self):
        with self.assertRaisesRegex(ValueError, 'Infeasible'):
            design_paulynomials(
                1, np.array([0.0]), None, None, np.array([2.0]),
                np.array([0.0]), None, None, verbose=True)
