"""Negative axes must index the same dimensions as NumPy positive axes."""
import unittest
import numpy as np
from numpy.testing import assert_array_equal
from qampy.core.segmentaxis import segment_axis

class TestSegmentNegativeAxis(unittest.TestCase):
    def test_negative_axis_frames_and_end_modes(self):
        for shape in ((5,), (5,7), (5,7,10)):
            a = np.arange(np.prod(shape)).reshape(shape)
            for axis in range(a.ndim):
                for mode in ("cut", "pad", "wrap"):
                    with self.subTest(shape=shape, axis=axis, mode=mode):
                        length, overlap = 4, 1
                        moved = np.moveaxis(a, axis, -1)
                        n = moved.shape[-1]
                        starts = list(range(0, n-length+1, length-overlap))
                        if mode != "cut" and starts[-1]+length<n:
                            starts.append(starts[-1]+length-overlap)
                        frames=[]
                        for start in starts:
                            inds=np.arange(start,start+length)
                            if mode=="wrap":
                                f=np.take(moved,inds % n,axis=-1)
                            else:
                                f=np.take(moved,np.minimum(inds,n-1),axis=-1).copy()
                                if mode=="pad":
                                    f[...,inds>=n]=-99
                            frames.append(f)
                        expected=np.stack(frames,axis=-2)
                        expected=np.moveaxis(expected,(-2,-1),(axis,axis+1))
                        actual=segment_axis(a,length,overlap,axis=axis-a.ndim,end=mode,endvalue=-99)
                        positive=segment_axis(a,length,overlap,axis=axis,end=mode,endvalue=-99)
                        assert_array_equal(actual,expected)
                        assert_array_equal(positive,expected)

    def test_invalid_axis_raises(self):
        with self.assertRaises(IndexError):
            segment_axis(np.arange(10),4,axis=-2)

if __name__=="__main__":
    unittest.main()
