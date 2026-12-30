import numpy as np
import pytest
from scipy.io import savemat
from qampy.core.io import ndarray_from_matlab


@pytest.mark.parametrize("i_shape,q_shape", [((1, 4), (1, 1)), ((2, 4), (1, 4)),
                                             ((4, 1), (1, 4))])
def test_single_pair_shape_broadcast_rejected(tmp_path, i_shape, q_shape):
    p = tmp_path / "data.mat"
    savemat(p, {"I": np.ones(i_shape), "Q": np.ones(q_shape)})
    with pytest.raises(ValueError, match="I/Q"):
        ndarray_from_matlab(p, [["I", "Q"]])


def test_multi_mode_pair_length_broadcast_rejected(tmp_path):
    p = tmp_path / "data.mat"
    savemat(p, {"I1": np.arange(4.), "Q1": np.ones(1),
                "I2": np.arange(4.), "Q2": np.arange(4.)})
    with pytest.raises(ValueError, match="I/Q"):
        ndarray_from_matlab(p, [["I1", "Q1"], ["I2", "Q2"]])


def test_valid_multidimensional_and_transposed_pair(tmp_path):
    p = tmp_path / "data.mat"
    i = np.arange(12.).reshape(3, 4)
    q = i + 1
    savemat(p, {"I": i, "Q": q})
    np.testing.assert_array_equal(ndarray_from_matlab(p, [["I", "Q"]]), i + 1j*q)
    np.testing.assert_array_equal(ndarray_from_matlab(p, [["I", "Q"]], transpose=True), (i + 1j*q).T)


def test_valid_separate_row_and_column_modes(tmp_path):
    p = tmp_path / "data.mat"
    i = np.arange(4.)
    q = i + 1
    savemat(p, {"I1": i[None, :], "Q1": q[:, None],
                "I2": (i+2)[:, None], "Q2": (q+3)[None, :]})
    np.testing.assert_array_equal(
        ndarray_from_matlab(p, [["I1", "Q1"], ["I2", "Q2"]]),
        np.vstack([i+1j*q, i+2+1j*(q+3)]),
    )
