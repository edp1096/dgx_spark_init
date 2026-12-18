"""Exercise NG6 row selection and adapter rollback without Torch, CUDA or model weights."""

import importlib.util
import mmap
from pathlib import Path
import unittest
import weakref

try:
    import numpy as np
except ImportError:
    np = None


def module():
    base = Path(__file__).resolve().parent
    if not (base / 'ngram_gather.py').is_file():
        base = base.parents[1] / 'internal/orchestrator/assets/qwen38fn_exl3'
    spec = importlib.util.spec_from_file_location('ngram_gather', base / 'ngram_gather.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Table:
    row_bytes, words_per_row, rows = 122, 61, 97

    def __init__(self):
        self.starts = np.array([0, 17, 32, self.rows])
        self.offsets = 26 + self.starts[:-1] * self.row_bytes
        self.fidx = np.zeros(3, dtype=np.int64)

        class Mapping(np.ndarray):
            pass

        size = self.offsets[0] + self.rows * self.row_bytes
        backing = mmap.mmap(-1, int(size))
        data = np.ndarray((size,), np.uint8, buffer=backing).view(Mapping)
        data._mmap = backing
        data[:] = np.arange(size, dtype=np.uint8)
        self.maps = [data]
        self.native = 0

    def gather(self, ids):
        self.native += 1
        body = self.maps[0][26:].view(np.int16).reshape(self.rows, self.words_per_row)
        return body[np.asarray(ids, dtype=np.int64).reshape(-1)]


@unittest.skipIf(np is None, 'NumPy required for EXL3 n-gram adapter')
class NG6Gather(unittest.TestCase):
    def setUp(self):
        self.ng = module()

    def test_row_order_and_decode_fallback(self):
        table = Table()
        ids = (np.arange(2048 * 16) % table.rows).reshape(16, 2048).T
        ids[7, :] = 96
        ids[25, :4] = [0, 16, 17, 32]
        expected = table.gather(ids)
        with self.ng.attach(table) as handle:
            self.assertIs(self.ng.attach(table), handle)
            self.assertTrue(handle.enabled)
            self.assertEqual(handle.workers, 8)
            rows = table.gather(ids)
            np.testing.assert_array_equal(rows, expected)
            self.assertTrue(rows.flags.c_contiguous)
            self.assertFalse(np.shares_memory(table.maps[0], rows))
            self.assertEqual(table.native, 1)
            table.gather(ids[:31])
            self.assertEqual(table.native, 2)
            table.gather(ids[:32])
            self.assertEqual(table.native, 2)
            for bad in (-1, table.rows):
                ids[-1, -1] = bad
                with self.assertRaises(IndexError):
                    table.gather(ids)
        self.assertNotIn('gather', vars(table))
        self.assertFalse(handle.enabled)
        self.assertFalse(handle.advised)
        handle.close()

    def test_ineligible_shard_layout_keeps_native_method(self):
        for mode in ('gap', 'multiple', 'odd', 'truncated'):
            with self.subTest(mode=mode):
                table = Table()
                if mode == 'gap':
                    table.offsets[1] += 2
                elif mode == 'multiple':
                    table.maps.append(table.maps[0])
                    table.fidx[2] = 1
                elif mode == 'odd':
                    table.offsets -= 1
                else:
                    table.maps[0] = table.maps[0][:-1]
                with self.ng.attach(table) as handle:
                    self.assertFalse(handle.enabled)
                    self.assertFalse(handle.advised)
                    self.assertNotIn('gather', vars(table))

    def test_rollback_and_lifetime(self):
        table = Table()
        with self.ng.attach(table) as handle:

            def replacement(ids):
                return ids

            table.gather = replacement
        self.assertIs(table.gather, replacement)
        table = Table()
        handle = self.ng.attach(table)
        self.addCleanup(handle.close)
        table.gather(np.zeros(2048, dtype=np.int64))
        ref = weakref.ref(table)
        del table
        self.assertIsNone(ref())


if __name__ == '__main__':
    unittest.main()
