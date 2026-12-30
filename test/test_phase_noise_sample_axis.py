import numpy as np
import pytest
from qampy.core.impairments import phase_noise, apply_phase_noise


@pytest.mark.parametrize("shape", [(2, 3, 5), (3, 2, 1, 7), (2, 1, 6)])
def test_phase_noise_independent_sample_records(shape, monkeypatch):
    increments = np.arange(1, np.prod(shape) + 1, dtype=float).reshape(shape) / 10
    monkeypatch.setattr(np.random, "normal", lambda scale, size: increments.copy())
    expected = np.cumsum(increments, axis=-1)
    np.testing.assert_allclose(phase_noise(shape, 1., 2.), expected)
    x = np.ones(shape, dtype=np.complex128)
    np.testing.assert_allclose(apply_phase_noise(x, 1., 2.), np.exp(1j*expected))


@pytest.mark.parametrize("shape", [(7,), (2, 7)])
def test_existing_sample_axis_unchanged(shape, monkeypatch):
    increments = np.arange(1, np.prod(shape) + 1, dtype=float).reshape(shape)
    monkeypatch.setattr(np.random, "normal", lambda scale, size: increments.copy())
    np.testing.assert_allclose(phase_noise(shape, 1., 2.), np.cumsum(increments, axis=-1))
