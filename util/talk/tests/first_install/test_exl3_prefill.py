"""Exercise the embedded EXL3 prefill dispatch without Torch or CUDA."""

import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call, patch
import unittest

BASE = Path(__file__).resolve().parents[2] / 'internal/orchestrator/assets/qwen38fn_exl3'


def module(name):
    spec = importlib.util.spec_from_file_location(name, BASE / (name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class PrefillStartup(unittest.TestCase):
    def setUp(self):
        self.compact = Mock()
        self.launch = module('launch')
        self.torch = SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda: (12, 1)))
        self.hc = SimpleNamespace(install=Mock(), TILE=(128, 64, 8, 3))
        modules = patch.dict(sys.modules, {'torch': self.torch, 'hc_f16': self.hc})
        modules.start()
        self.addCleanup(modules.stop)

    def test_select_and_report(self):
        self.compact.prefill_profile.return_value = {'paired_calls': 49, 'tile_rows': 32}
        profile = self.launch.install_prefill('sc268', 32, self.compact)
        self.compact.install.assert_called_once_with(tile_rows=32)
        self.hc.install.assert_called_once_with()
        self.assertEqual(profile()['profile'], 'paired-prefill-v2')
        self.assertEqual(profile()['hc_tile'], [128, 64, 8, 3])
        self.compact.prefill_profile.return_value['paired_calls'] += 1
        self.assertEqual(profile()['paired_calls'], 50)

    def test_stock_and_mtp4(self):
        for variant in ('abliterated', 'sc268-mtp4', 'sc268-base'):
            with self.assertRaises(ValueError):
                self.launch.install_prefill(variant, 32, self.compact)
            profile = self.launch.install_prefill(variant, 16, self.compact)
            self.assertEqual(profile()['tile_rows'], 16)
        self.hc.install.assert_not_called()

    def test_unsupported_device(self):
        self.torch.cuda.get_device_capability = lambda: (9, 0)
        profile = self.launch.install_prefill('sc268', 32, self.compact)
        self.compact.install.assert_called_once_with(tile_rows=16)
        self.assertEqual(profile()['fallback'], 'device')
        self.hc.install.assert_not_called()

    def test_compiler_error(self):
        self.compact.install.side_effect = [RuntimeError('build failed'), None]
        with patch('builtins.print') as log:
            profile = self.launch.install_prefill('sc268', 32, self.compact)
        log.assert_called_once()
        self.assertEqual(self.compact.install.call_args_list, [call(tile_rows=32), call(tile_rows=16)])
        self.hc.install.assert_not_called()
        self.assertEqual(profile(), {'profile': 'compact-parallel-v1', 'tile_rows': 16, 'fallback': 'build'})


class Tensor:
    """A contiguous tensor with only the first dimension sliceable."""

    def __init__(self, shape, device='cuda', dtype='int32', storage=None):
        self.shape = shape if isinstance(shape, tuple) else (shape,)
        self.device = device
        self.dtype = dtype
        self.storage = storage if storage is not None else object()

    def __getitem__(self, idx):
        assert isinstance(idx, slice) and idx.start is None and idx.step is None
        assert idx.stop <= self.shape[0], 'slice would overrun capacity'
        return Tensor((idx.stop, *self.shape[1:]), storage=self.storage)

    def zero_(self):
        pass

    def stride(self, dim):
        return self.shape[dim + 1]

    def numel(self):
        return self.shape[0]


class Scratch(SimpleNamespace):
    def window(self, rows):
        return Tensor(513), Tensor((513, rows))


class PrefillDispatch(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.triton = SimpleNamespace(
            jit=lambda fn: self,
            cdiv=lambda a, b: (a + b - 1) // b,
            next_power_of_2=lambda a: 1 << (a - 1).bit_length(),
            language=SimpleNamespace(constexpr=int),
        )
        base_ext = SimpleNamespace(group=self.event('group'), rot_in=self.event('input'))

        def original(x, pick, wts, ex, s, out, R, limit, act_mode, group):
            return self.event('base')(x, pick, wts, ex, s, out, R, limit, act_mode, group)

        self.experts = SimpleNamespace(routed=original, _ext=lambda: base_ext, ACT_F32=1)
        self.original = original
        tp = SimpleNamespace(cuda=SimpleNamespace(exl3=SimpleNamespace(experts=self.experts)))
        mods = {
            'torch': SimpleNamespace(empty=Tensor, int32='int32'),
            'triton': self.triton,
            'triton.language': self.triton.language,
            'tensorfold': tp,
            'tensorfold.cuda': tp.cuda,
            'tensorfold.cuda.exl3': tp.cuda.exl3,
        }
        mpatch = patch.dict(sys.modules, mods)
        mpatch.start()
        self.addCleanup(mpatch.stop)
        self.p = module('paired_experts')
        self.ext = SimpleNamespace(gateup=self.event('gateup'), down=self.event('down'))
        self.p.extension = lambda: self.ext
        sys.modules['paired_experts'] = self.p
        self.c = module('compact_experts')
        self.ex = SimpleNamespace(cb=2, count=513, dims=2560, width=640, k2_gu=(5, 12), k2_d=(6, 12))
        self.s = Scratch(
            rows=2048,
            slots=11,
            count_experts=513,
            cfg_gu=(8, 4, 4, 1),
            cfg_d=(8, 4, 1, 1),
            count=Tensor(1),
            y=Tensor((2048 * 11, 2560)),
        )
        for key in [
            'gate_ptr',
            'up_ptr',
            'down_ptr',
            'gate_k2',
            'up_k2',
            'down_k2',
            'suh_g',
            'suh_u',
            'suh_d',
            'svh_g',
            'svh_u',
            'svh_d',
        ]:
            setattr(self.ex, key, key)
        for key in ['xg', 'xu', 'xd']:
            setattr(self.s, key, key)
        self.c.install(32)

    def event(self, name):
        def record(*args, **kwargs):
            self.events.append((name, args))

        return record

    def __getitem__(self, grid):
        self.assertEqual(grid, (513,))
        return self.event('compact')

    def invoke(self, r, wts=None, group=True, limit=float('inf'), act=1):
        self.events.clear()
        output = self.experts.routed(
            Tensor((r, 2560)), Tensor((r, 11)), wts, self.ex, self.s, None, r, limit, act, group
        )
        names = [n for n, args in self.events]
        if 'gateup' in names:
            self.assertEqual(names, ['group', 'compact', 'input', 'gateup', 'down'])
            self.assertEqual(output.shape, (r * 11, 2560))
            self.assertEqual(self.events[1][1][-1], 32)
            self.assertEqual(self.events[3][1][-4:], (r * 11, 11, limit, act))
            self.assertEqual(self.events[4][1][-2:], (r * 11, 11))
            self.assertEqual(self.events[3][1][8].shape[1], 32)
            return 32
        if names == ['base']:
            self.assertEqual(self.events[0][1][-1], group)
            return 0
        self.assertEqual(names, ['group', 'compact', 'base'])
        self.assertEqual(self.events[1][1][-1], 16)
        self.assertEqual(self.events[2][1][-1], False)
        return 16

    def test_install_failure_and_fallback(self):
        self.experts.routed = self.original
        self.c.set_tile_rows(16)
        with patch.object(self.p, 'extension', side_effect=RuntimeError('compile failed')):
            with patch.dict(os.environ, {'SPARKTALK_EXL3_TILE_ROWS': '32'}):
                with self.assertRaisesRegex(RuntimeError, 'compile failed'):
                    self.c.install()
                self.assertIs(self.experts.routed, self.original)
                self.assertEqual(self.c.prefill_profile()['tile_rows'], 16)
                self.c.install(tile_rows=16)
                self.assertEqual(self.invoke(2048), 16)

    def test_profile_does_not_count_failed_dispatch(self):
        def failed(*args):
            raise RuntimeError('launch failed')

        with patch.object(self.ext, 'down', failed):
            with self.assertRaisesRegex(RuntimeError, 'launch failed'):
                self.invoke(512)
            self.assertEqual(self.c.prefill_profile()['paired_calls'], 0)
            self.assertFalse(any(name == 'base' for name, _ in self.events))

    def test_threshold(self):
        for r in [1, 16, 127]:
            self.assertEqual(self.invoke(r), 0)
        for r in [128, 255, 256, 511]:
            self.assertEqual(self.invoke(r), 16)
        for r in [512, 513, 1024, 2047, 2048]:
            self.assertEqual(self.invoke(r), 32)
        self.assertEqual(self.invoke(2049), 0)
        self.assertEqual(self.invoke(2048, group=False), 0)
        self.assertEqual(self.invoke(2048, wts=Tensor(1)), 16)
        self.assertEqual(self.invoke(2048, limit=2.5, act=0), 32)
        self.assertEqual(self.c.prefill_profile(), dict(tile_rows=32, min_paired_rows=512, paired_calls=6))

    def test_guards(self):
        for obj, key, val in [
            (self.ex, 'cb', 1),
            (self.ex, 'k2_gu', (4, 12)),
            (self.ex, 'k2_d', (5, 13)),
            (self.ex, 'width', 1280),
            (self.ex, 'dims', 1280),
            (self.ex, 'count', 512),
            (self.s, 'slots', 12),
            (self.s, 'count_experts', 514),
            (self.s, 'cfg_gu', (4, 4, 4, 1)),
            (self.s, 'cfg_d', (8, 4, 2, 1)),
        ]:
            with patch.object(obj, key, val):
                self.assertEqual(self.invoke(1024), 16)
        self.assertEqual(self.c.prefill_profile()['paired_calls'], 0)

    def test_capture_addresses(self):
        self.assertIs(self.c.install(), self.original)
        self.assertEqual(self.invoke(512), 32)
        ptr = self.events[3][1][8].storage
        self.c.set_tile_rows(16)
        self.assertEqual(self.c.prefill_profile(), dict(tile_rows=16, min_paired_rows=None, paired_calls=0))
        self.assertEqual(self.invoke(2048), 16)
        self.c.set_tile_rows(32)
        self.assertEqual(self.invoke(2048), 32)
        self.assertIs(ptr, self.events[3][1][8].storage)
        with self.assertRaises(ValueError):
            self.c.set_tile_rows(64)
        self.assertEqual(self.c.prefill_profile()['tile_rows'], 32)


if __name__ == '__main__':
    unittest.main()
