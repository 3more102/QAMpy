import numpy as np
import pytest
from numpy.testing import assert_array_equal

from qampy.core.impairments import quantize_signal_New


def test_normalized_real_vector_uses_samples_and_saturates():
    samples = np.array([-1.4, -0.7, -0.1, 0.0, 0.3, 0.8, 1.4], dtype=np.float32)
    actual = quantize_signal_New(samples, nbits=2, rescale_in=False, rescale_out=False)
    assert_array_equal(actual, [-0.75, -0.75, -0.25, 0.25, 0.25, 0.75, 0.75])
    assert actual.dtype == samples.dtype


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_normalized_complex_modes_keep_iq_and_order(dtype):
    samples = np.array([[-0.9+0.8j, 0.5-0.5j], [0.1-0.1j, -0.1+0.1j]], dtype=dtype)
    actual = quantize_signal_New(samples, nbits=2, rescale_in=False, rescale_out=False)
    assert_array_equal(actual, [[-0.75+0.75j, 0.75-0.25j], [0.25-0.25j, -0.25+0.25j]])
    assert actual.dtype == samples.dtype


def test_optional_scaling_still_restores_input_swing():
    samples = np.array([-2.0, 2.0])
    actual = quantize_signal_New(samples, nbits=2, rescale_in=True, rescale_out=True)
    assert_array_equal(actual, [-1.5, 1.5])


def test_signal_metadata_hook_receives_actual_quantized_iq():
    class Signal(np.ndarray):
        def recreate_from_np_array(self, values):
            new = values.view(Signal)
            new.fs = self.fs
            return new

    samples = np.array([[-0.7+0.6j, 0.1-0.2j]], dtype=np.complex64).view(Signal)
    samples.fs = 2e9
    actual = quantize_signal_New(samples, nbits=2, rescale_in=False, rescale_out=False)
    assert_array_equal(actual, [[-0.75+0.75j, 0.25-0.25j]])
    assert actual.dtype == samples.dtype
    assert actual.fs == samples.fs
