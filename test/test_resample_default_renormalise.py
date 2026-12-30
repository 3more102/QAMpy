import numpy as np
import pytest

from qampy.core.resample import rrcos_resample, resample_poly


@pytest.mark.parametrize("fold,fnew", [(1, 1), (2, 5), (3, 2), (4, 3)])
@pytest.mark.parametrize("renormalise", [True, False])
def test_default_filter_keeps_renormalisation_option(fold, fnew, renormalise):
    x = np.arange(1, 33, dtype=float) + 1j * np.arange(32, 0, -1)
    y = rrcos_resample(x, fold, fnew, renormalise=renormalise)
    ref = resample_poly(x, fold, fnew, renormalise=renormalise)
    np.testing.assert_allclose(y, ref)
    if renormalise:
        np.testing.assert_allclose(y.mean(), 0., atol=1e-12)
        np.testing.assert_allclose(np.mean(abs(y)**2), np.mean(abs(x)**2))
