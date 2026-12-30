import numpy as np
import pytest

from qampy.core.filter import rrcos_pulseshaping


@pytest.mark.parametrize("shape", [(2, 13), (3, 16), (2, 3, 15), (3, 3)])
def test_spectral_pulseshaping_filters_each_mode_on_sample_axis(shape):
    rng = np.random.default_rng(25)
    sig = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    out = rrcos_pulseshaping(sig, 2., 1., 0.25, taps=None)
    expected = np.empty_like(sig)
    for idx in np.ndindex(shape[:-1]):
        expected[idx] = rrcos_pulseshaping(sig[idx], 2., 1., 0.25, taps=None)
    np.testing.assert_allclose(out, expected, atol=1e-12)


def test_spectral_single_mode_dc_is_unchanged():
    np.testing.assert_allclose(rrcos_pulseshaping(np.ones(15), 2., 1., 0.25, taps=None), 1.)
