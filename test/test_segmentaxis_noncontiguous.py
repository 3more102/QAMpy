"""Regression for the existing copy fallback when the source is strided."""
import importlib.util
import pathlib
import unittest
import warnings
import numpy as np

# The module has no dependencies on QAMpy's optional compiled extensions.
SPEC = importlib.util.spec_from_file_location(
    'segmentaxis', pathlib.Path(__file__).resolve().parents[1]
    / 'qampy' / 'core' / 'segmentaxis.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def reference(a, length, overlap, axis):
    # Independent ordinary Python slicing: stack actual frames, not raw strides.
    slices = []
    for start in range(0, a.shape[axis] - length + 1, length - overlap):
        index = [slice(None)] * a.ndim
        index[axis] = slice(start, start + length)
        slices.append(a[tuple(index)])
    return np.stack(slices, axis=axis)


class NoncontiguousSegmentTest(unittest.TestCase):
    def test_noncontiguous_cut(self):
        source = np.arange(9 * 11 * 13).reshape(9, 11, 13)
        sources = (
            source[::2, :, ::2], source[:, ::-1, ::2],
            source.T, source[1::2, 1::2, 1:],
            source[:, :, ::-1], source[::3, ::2, :],
            np.arange(20)[::-2], np.arange(20)[::2],
        )
        for a in sources:
            for axis in range(a.ndim):
                for length, overlap in ((2, 0), (3, 1), (3, 2)):
                    if a.shape[axis] < length:
                        continue
                    with self.subTest(shape=a.shape, strides=a.strides,
                                      axis=axis, length=length, overlap=overlap):
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore', UserWarning)
                            got = MODULE.segment_axis(a, length, overlap, axis)
                        np.testing.assert_array_equal(got, reference(a, length, overlap, axis))

    def test_contiguous_view_remains_a_view(self):
        a = np.arange(16).reshape(4, 4)
        got = MODULE.segment_axis(a, 2, 1, 0)
        self.assertTrue(np.shares_memory(a, got))
        got[0, 0, 0] = -99
        self.assertEqual(a[0, 0], -99)

if __name__ == '__main__':
    unittest.main()
