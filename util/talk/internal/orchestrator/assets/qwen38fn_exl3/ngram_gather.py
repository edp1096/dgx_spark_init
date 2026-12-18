"""Concurrent, lossless row fetch for the contiguous Qwen EXL3 NG6 layout."""

from concurrent.futures import ThreadPoolExecutor
import mmap
import operator
import weakref

import numpy as np


def _rows(table):
    """A checked view over all shards in global id order. No weight data copied."""
    if (
        getattr(table, 'row_bytes', None) != 122
        or getattr(table, 'words_per_row', None) != 61
        or len(table.maps) != 1
    ):
        return None
    base = table.maps[0]
    starts, offsets, files = map(np.asarray, (table.starts, table.offsets, table.fidx))
    count = int(table.rows)
    if (
        count <= 0
        or offsets.ndim != 1
        or offsets.size == 0
        or starts.shape != (offsets.size + 1,)
        or files.shape != offsets.shape
        or starts[0] != 0
        or starts[-1] != count
        or np.any(starts[1:] <= starts[:-1])
        or np.any(files != 0)
        or base.ndim != 1
        or base.dtype != np.uint8
        or not base.flags.c_contiguous
    ):
        return None
    first = int(offsets[0])
    if (
        first < 0
        or first % 2
        or first + count * table.row_bytes > base.nbytes
        or not np.array_equal(offsets, first + starts[:-1] * table.row_bytes)
    ):
        return None
    return np.ndarray((count, table.words_per_row), np.int16, buffer=base, offset=first)


def _copy(rows, ids, out):
    # Bounds are checked by gather. clip avoids the temporary for mode='raise'.
    np.take(rows, ids, axis=0, out=out, mode='clip')


class Gather:
    """One table's lookup policy. Close once no callers remain, after engine shutdown."""

    def __init__(self, table, workers=8, min_ids=512, random_access=True):
        self.workers = operator.index(workers)
        self.min_ids = operator.index(min_ids)
        if self.workers < 1 or self.min_ids < 1:
            raise ValueError('workers and min_ids must be positive')
        # Do not retain a bound method. The table owns its installed adapter.
        self._table = weakref.ref(table)
        self._rows = _rows(table)
        self._pool = None
        self._advised = None
        if self._rows is None:
            return
        if self.workers > 1:
            self._pool = ThreadPoolExecutor(max_workers=self.workers - 1, thread_name_prefix='ng6')
        if random_access:
            backing = getattr(table.maps[0], '_mmap', None)
            try:
                backing.madvise(mmap.MADV_RANDOM)
                self._advised = backing
            except (AttributeError, OSError, ValueError):
                pass

    @property
    def enabled(self):
        return self._rows is not None

    @property
    def advised(self):
        return self._advised is not None

    def _native(self, ids):
        table = self._table()
        if table is None:
            raise RuntimeError('N-gram table has been released')
        return type(table).gather(table, ids)

    def gather(self, ids):
        rows = self._rows
        if rows is None or (isinstance(ids, np.ndarray) and ids.size < self.min_ids):
            return self._native(ids)
        flat = np.asarray(ids, dtype=np.int64).reshape(-1)
        n = flat.size
        if n < self.min_ids:
            return self._native(flat)
        if flat.min() < 0 or flat.max() >= rows.shape[0]:
            raise IndexError(f'n-gram row outside [0, {rows.shape[0]})')

        out = np.empty((n, rows.shape[1]), dtype=np.int16)
        # Each thread writes a disjoint range in request order. The caller is
        # one of the workers so 8 workers use at most 7 extra threads.
        jobs = min(self.workers, (n + 511) // 512)
        if jobs == 1:
            _copy(rows, flat, out)
            return out
        stride = (n + jobs - 1) // jobs
        pending = [
            self._pool.submit(_copy, rows, flat[i : i + stride], out[i : i + stride])
            for i in range(stride, n, stride)
        ]
        _copy(rows, flat[:stride], out[:stride])
        for job in pending:
            job.result()
        return out

    def close(self):
        """Restore only our own instance override. Call after dispatch has stopped."""
        table = self._table()
        if table is not None and getattr(vars(table).get('gather'), '__self__', None) is self:
            del table.gather
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        if self._advised is not None:
            try:
                self._advised.madvise(mmap.MADV_NORMAL)
            except (OSError, ValueError):
                pass
            self._advised = None
        self._rows = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def configure(table, workers=8, min_ids=512, random_access=True):
    """Return a gather handle for controlled tests. The table's original method stays in place."""
    return Gather(table, workers, min_ids, random_access)


def attach(table, workers=8, min_ids=512, random_access=True):
    """Use after prefetch and before serving. Unsupported layouts keep their native method."""
    existing = getattr(table.gather, '__self__', None)
    if isinstance(existing, Gather):
        return existing
    if 'gather' in vars(table):
        raise RuntimeError('This n-gram table already has a custom gather method')
    handle = configure(table, workers, min_ids, random_access)
    if handle.enabled:
        table.gather = handle.gather
    return handle
