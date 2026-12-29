"""Check the optical receiver delay against time-domain sampled tones."""
import unittest

import numpy as np

from qampy.core.analog_frontend import comp_rf_delay


class TestRFDelaySampling(unittest.TestCase):
    def test_integer_delay(self):
        rng = np.random.default_rng(123)
        for n in (31, 32, 63, 64):
            for fs in (2, 8, 50e9):
                for shape in ((n,), (2, n)):
                    for samples in (-7, -1, 0, 1, 5):
                        with self.subTest(n=n, fs=fs, shape=shape, samples=samples):
                            source = rng.normal(size=shape)
                            expected = np.roll(source, samples, axis=-1)
                            actual = comp_rf_delay(source, samples / fs, fs)
                            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_fractional_delay(self):
        for n in (31, 32, 63, 64):
            for fs in (2, 8, 50e9):
                for samples in (-2.75, -.5, 0, .5, 3.25):
                    with self.subTest(n=n, fs=fs, samples=samples):
                        phase = 2 * np.pi * np.arange(n) / n
                        source = np.stack((.7 * np.cos(2 * phase) + .2,
                                           -.3 * np.sin(4 * phase) + .6))
                        shifted = 2 * np.pi * (np.arange(n) - samples) / n
                        expected = np.stack((.7 * np.cos(2 * shifted) + .2,
                                             -.3 * np.sin(4 * shifted) + .6))
                        np.testing.assert_allclose(
                            comp_rf_delay(source, samples / fs, fs), expected,
                            rtol=1e-12, atol=1e-12)
