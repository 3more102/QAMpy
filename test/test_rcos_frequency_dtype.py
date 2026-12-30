import numpy as np
import pytest

from qampy.core.special_fcts import rcos_freq, rrcos_freq


@pytest.mark.parametrize("dtype", [np.int16, np.int32, np.int64])
def test_integral_frequency_grid_keeps_fractional_gain(dtype):
    f = np.arange(-8, 9, dtype=dtype)
    # T=1/8, roll-off=1/2: passband up to 2 Hz, transition to 6 Hz.
    x = np.abs(f.astype(float))
    expected = np.where(x <= 2, 0.125,
                        np.where(x < 6, (1 + np.cos(np.pi*(x-2)/4))/16, 0))
    np.testing.assert_allclose(rcos_freq(f, 0.5, 0.125), expected, atol=1e-15)
    np.testing.assert_allclose(rrcos_freq(f, 0.5, 0.125), np.sqrt(expected), atol=1e-15)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_floating_grid_preserves_dtype(dtype):
    f = np.arange(-8, 9, dtype=dtype)
    rc = rcos_freq(f, 0.5, 0.125)
    assert rc.dtype == dtype
    assert rc[8] == 0.125
    np.testing.assert_allclose(rc[12], 0.0625, rtol=1e-6)
    assert rc[16] == 0
