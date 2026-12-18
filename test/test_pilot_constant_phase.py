"""Apply pilot phase offsets along the mode axis, not the sample axis."""

import numpy as np
import pytest

from qampy import phaserec


def test_single_mode_pilot_estimate_corrects_a_vector():
    reference = np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j])
    received = reference * np.exp(0.37j)
    estimated = phaserec.find_pilot_const_phase(received, reference)
    corrected = phaserec.correct_pilot_const_phase(received, estimated)
    assert corrected.shape == received.shape
    np.testing.assert_allclose(corrected, reference, atol=1e-14, rtol=0)


@pytest.mark.parametrize("as_column", [False, True])
def test_phase_correction_uses_one_offset_for_each_mode(as_column):
    # A square input makes wrong-axis broadcasting legal but inaccurate.
    reference = np.array([[1 + 1j, -1 + 1j], [1 - 1j, -1 - 1j]])
    phases = np.array([0.23, -0.49])
    received = reference * np.exp(1j * phases[:, None])
    offsets = phases[:, None] if as_column else phases
    corrected = phaserec.correct_pilot_const_phase(received, offsets)
    assert corrected.shape == received.shape
    np.testing.assert_allclose(corrected, reference, atol=1e-14, rtol=0)


def test_phase_correction_rejects_nonvector_offsets_even_when_sizes_match():
    with pytest.raises(ValueError, match="offset"):
        phaserec.correct_pilot_const_phase(np.ones((4, 2), complex), np.zeros((2, 2)))
