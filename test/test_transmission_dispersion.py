"""Smoke-test dispersion through QAMpy's public transmission convenience API."""

import numpy as np
import pytest

from qampy import impairments, signals


@pytest.mark.parametrize("accumulated", [0, 2.5e-4, -2.5e-4])
def test_transmission_applies_the_configured_accumulated_dispersion(accumulated):
    size, sample_rate, bin_index = 128, 32e9, 17
    prototype = signals.SignalQAMGrayCoded(16, size, fb=sample_rate, nmodes=1)
    tone = np.exp(2j * np.pi * bin_index * np.arange(size) / size)[None, :]
    signal = prototype.recreate_from_np_array(tone)
    without_dispersion = impairments.simulate_transmission(signal)
    np.testing.assert_array_equal(without_dispersion, tone)

    output = impairments.simulate_transmission(signal, dispersion=accumulated)

    # Independent gain for one complex exponential at a known FFT bin.
    omega = (2 * np.pi * bin_index / size) * sample_rate
    integrated_beta2 = accumulated * (1550e-9)**2 / (2 * np.pi * 299792458)
    gain = np.exp(-0.5j * omega**2 * integrated_beta2)
    assert type(output) is type(signal)
    assert output.fs == signal.fs
    assert output.shape == signal.shape
    np.testing.assert_allclose(output, tone * gain, atol=1e-12, rtol=0)
