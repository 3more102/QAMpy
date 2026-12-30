import numpy as np
import pytest

from qampy.core.filter import pre_filter


@pytest.mark.parametrize("n", [7, 8, 15, 16])
@pytest.mark.parametrize("bw", [0.0, 0.01, 0.25, 0.5, 1.0])
def test_filter_keeps_requested_centered_bins(n, bw):
    # One independent Fourier basis signal per bin.
    k = np.arange(-(n//2), n-n//2)
    tones = np.exp(2j*np.pi*k[:, None]*np.arange(n)/n)
    edge = int(n*bw/2)
    gain = (np.arange(n)>=edge) & (np.arange(n)<n-edge)
    if bw == 1:
        gain[:] = False
    expected = tones*gain[:, None]
    np.testing.assert_allclose(pre_filter(tones, bw), expected, atol=1e-12)
    np.testing.assert_allclose(pre_filter(tones[n//2], bw), expected[n//2], atol=1e-12)


@pytest.mark.parametrize("bw", [-0.1, 1.1, np.nan, np.inf])
def test_invalid_rejected_fraction(bw):
    with pytest.raises(ValueError, match="bw"):
        pre_filter(np.ones(8, dtype=complex), bw)
