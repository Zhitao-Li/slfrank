import unittest
import numpy as np
import numpy.testing as npt
from slfrank.linop import DiagSum


class TestLinop(unittest.TestCase):

    def test_DiagSum(self):
        X = np.array([[1, 2], [3, 4]])
        A = DiagSum(2)
        npt.assert_allclose(A(X), [2, 5, 3])


if __name__ == '__main__':
    unittest.main()
