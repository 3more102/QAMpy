import numpy as np
import pytest

from qampy.core.special_fcts import rcos_time


@pytest.mark.parametrize("beta", [0.125, 0.25, 0.5, 1.0])
def test_raised_cosine_removable_singularity(beta):
    T = 2.0
    t = T / (2 * beta)
    samples = np.array([-t, 0, t])
    expected = np.pi / 4 * np.sinc(t / T)
    with np.errstate(divide="raise", invalid="raise"):
        actual = rcos_time(samples, beta, T)
    np.testing.assert_allclose(actual, [expected, 1.0, expected], atol=1e-14)


def test_zero_rolloff_unchanged():
    samples = np.linspace(-8, 8, 33)
    np.testing.assert_array_equal(rcos_time(samples, 0, 2), np.sinc(samples / 2))


@pytest.mark.parametrize("beta", [0.25, 0.5, 0.75, 1.0])
def test_raised_cosine_near_singularity(beta):
    from scipy.integrate import quad

    T = 2.0
    samples = T / (2 * beta) * np.array([1 - 1e-10, 1 + 1e-10])
    lower = (1 - beta) / (2 * T)
    upper = (1 + beta) / (2 * T)
    # Independently integrate the even raised-cosine spectrum.
    expected = [
        2 * (quad(lambda f: T * np.cos(2 * np.pi * f * t), 0, lower)[0]
             + quad(lambda f: T / 2
                    * (1 + np.cos(np.pi * T / beta * (f - lower)))
                    * np.cos(2 * np.pi * f * t), lower, upper)[0])
        for t in samples
    ]
    np.testing.assert_allclose(rcos_time(samples, beta, T), expected, atol=2e-12)
