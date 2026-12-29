"""Moving-average regression for sampled integer waveforms."""
import numpy as np
import pytest

from qampy.core.filter import moving_average


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16, np.uint16,
                                  np.int32, np.uint32, np.bool_])
@pytest.mark.parametrize("mode_count", [1, 2])
@pytest.mark.parametrize("width", [1, 2, 3, 7])
def test_moving_average_integer_accumulation(dtype, mode_count, width):
    if dtype is np.bool_:
        vals = [True, True, False, True, True, True, False]
    else:
        maxval = np.iinfo(dtype).max
        vals = [maxval, maxval-1, 1, maxval, 0, maxval-2, maxval]
    signal = np.array(vals, dtype=dtype)
    if mode_count == 2:
        signal = np.stack([signal, signal[::-1]])
    rows = np.atleast_2d(signal)
    expected = np.array([[sum(int(v) for v in row[i:i+width]) / width
                          for i in range(row.size-width+1)] for row in rows])
    if mode_count == 1:
        expected = expected[0]
    actual = moving_average(signal, width)
    np.testing.assert_array_equal(actual, expected)
