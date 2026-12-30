import numpy as np
import pytest
from qampy.core.filter import filter_signal


@pytest.mark.parametrize("kind", ["gauss", "exp"])
@pytest.mark.parametrize("n", [7, 8, 13, 16])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_fft_bin_gain(kind, n, dtype):
    fs, cutoff = 20., 7.
    t = np.arange(n)
    x = np.vstack([np.ones(n), np.exp(2j*np.pi*t/n)]).astype(dtype)
    y = filter_signal(x, fs, cutoff, ftype=kind)
    width = cutoff/(2*np.sqrt(2*np.log(2))) if kind == "gauss" else cutoff/(np.sqrt(2*np.log(2)**2))
    f = fs/n
    gain = np.exp(-f*f/(2*width*width)) if kind == "gauss" else np.exp(-abs(f)/(np.sqrt(2)*width))
    np.testing.assert_allclose(y, x*np.array([1,gain])[:,None], rtol=2e-6, atol=2e-6)
    assert y.dtype == x.dtype
