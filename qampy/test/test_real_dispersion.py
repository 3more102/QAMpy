"""Chromatic dispersion must preserve the complex optical envelope."""
import numpy as np
import pytest

from qampy.core.impairments import add_dispersion


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_single_tone_dispersion_has_expected_phase_and_power(dtype):
    n, fs, wl, D, length = 64, 64e9, 1550e-9, 17e-6, 80e3
    bins = np.array([11, 19])
    tones = np.cos(2 * np.pi * bins[:, None] * np.arange(n) / n).astype(dtype)
    phase = -np.pi * (bins * fs / n) ** 2 * D * wl ** 2 * length / 299792458
    expected = tones * np.exp(1j * phase[:, None])
    result = add_dispersion(tones, fs, D, length, wl)
    np.testing.assert_allclose(result, expected, rtol=3e-6, atol=6e-7)
    np.testing.assert_allclose(np.sum(np.abs(result) ** 2, axis=-1),
                               np.sum(np.abs(tones) ** 2, axis=-1), rtol=3e-6)
    assert result.dtype == np.result_type(dtype, np.complex64)
