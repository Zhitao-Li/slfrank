import unittest
from unittest.mock import patch

import numpy as np

from slfrank import design_paulynomials, design_rf


class TestDesignRF(unittest.TestCase):
    def test_ripple_margin_keeps_design_grid_and_unconstrained_points(self):
        with patch('slfrank.design.DesignPaulynomials', side_effect=StopIteration) as solver:
            with self.assertRaises(StopIteration):
                design_rf(n=16)
            with self.assertRaises(StopIteration):
                design_rf(n=16, ripple_margin=0.1)

        original, tightened = [call.args for call in solver.call_args_list]
        np.testing.assert_array_equal(tightened[1], original[1])
        for index in (3, 5, 7):
            nominal = original[index]
            expected = np.where(nominal < 1, 0.9 * nominal, nominal)
            np.testing.assert_allclose(tightened[index], expected, rtol=1e-12, atol=0)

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
