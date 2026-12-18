from io import BytesIO

import numpy as np
import pytest

from qampy.core.impairments import apply_DAC_filter


@pytest.mark.parametrize('dtype', (np.float32, np.complex64))
@pytest.mark.parametrize('shape', ((8,), (2, 8)))
def test_measured_dac_preserves_calibrated_delay_and_input_shape(dtype, shape):
    f = np.linspace(0, .5, 321)
    calibration = BytesIO()
    np.savez(calibration, dac_res_ch1=np.stack((f, np.ones_like(f), -2*np.pi*f), axis=1))
    calibration.seek(0)
    signal = np.zeros(shape, dtype=dtype)
    signal[..., 0] = 1 if dtype == np.float32 else 1+2j
    output = apply_DAC_filter(signal, 1, fn=calibration)
    assert output.shape == signal.shape
    np.testing.assert_allclose(output, np.roll(signal, 1, axis=-1), atol=1e-6)
