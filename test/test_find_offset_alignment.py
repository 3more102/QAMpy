import numpy as np
import pytest
from qampy.core.utils import find_offset
from qampy.core.ber_functions import sync_rx2tx, sync_tx2rx, DataSyncError


@pytest.mark.parametrize("dtype", ["<u2", ">u2", "<u4", ">u4"])
def test_skips_unaligned_byte_match(dtype):
    dt = np.dtype(dtype)
    # Pattern occurs at byte offset 1 and at a later actual element boundary.
    n = dt.itemsize
    needle = bytes(range(1, n+1))
    stream = b"\xff" + needle + b"\xff"*(n-1) + needle + b"\xff"*n
    data = np.frombuffer(stream, dtype=dt)
    sequence = np.frombuffer(needle, dtype=dt)
    assert find_offset(sequence, data) == 2


def test_unaligned_only_is_not_a_match():
    data = np.frombuffer(b"\xff\x01\x02\xff", dtype="<u2")
    sequence = np.frombuffer(b"\x01\x02", dtype="<u2")
    with pytest.raises(ValueError):
        find_offset(sequence, data)
    for sync in (sync_rx2tx, sync_tx2rx):
        with pytest.raises(DataSyncError):
            sync(data, sequence, Lsync=1, imax=1)


def test_public_sync_correct_offset():
    tx = np.frombuffer(b"\xff\x01\x02\xff\x01\x02\x11\x22", dtype="<u2")
    rx = tx[2:].copy()
    for sync in (sync_rx2tx, sync_tx2rx):
        offset, _ = sync(tx, rx, Lsync=1, imax=1)
        assert offset == 2


def test_single_byte_control():
    tx = np.array([0, 1, 0, 1, 1, 0], dtype=np.uint8)
    assert find_offset(np.array([1, 1], dtype=np.uint8), tx) == 3
