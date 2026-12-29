"""Check ideal WDM filter selection using exact periodic tones."""
import unittest

import numpy as np

from qampy.core.filter import pre_filter_wdm


class TestWDMPassband(unittest.TestCase):
    def test_selects_center_frequency(self):
        for n in (31, 32, 63, 64):
            for os in (2, 4, 8):
                for center in (-4, 0, 4):
                    for shape in ((n,), (2, n)):
                        with self.subTest(n=n, os=os, center=center, shape=shape):
                            k = np.arange(n)
                            wanted = np.exp(2j * np.pi * center * k / n)
                            unwanted = .3 * np.exp(2j * np.pi * (center + 3) * k / n)
                            sig = wanted + unwanted
                            if len(shape) == 2:
                                sig = np.stack((sig, 2j * sig))
                                wanted = np.stack((wanted, 2j * wanted))
                            got = pre_filter_wdm(sig, 1.5 * os / n, os, center * os / n)
                            self.assertEqual(got.shape, shape)
                            np.testing.assert_allclose(got, wanted, rtol=1e-12, atol=1e-12)

    def test_dc_only(self):
        for n in (15, 16, 31, 32):
            source = np.arange(n, dtype=float)
            np.testing.assert_allclose(pre_filter_wdm(source, 1/n, 1), source.mean(),
                                       rtol=1e-12, atol=1e-12)
