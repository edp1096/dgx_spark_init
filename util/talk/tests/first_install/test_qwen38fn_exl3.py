import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

assets = Path(__file__).resolve().parents[2] / 'internal/orchestrator/assets/qwen38fn_exl3'


def module(name):
    spec = importlib.util.spec_from_file_location(name, assets / (name + '.py'))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


launch = module('launch')
sc = module('qwen268')


def checkpoint(root):
    root.mkdir()
    cfg = {'text_config': {'max_position_embeddings': 262144, 'rope_parameters':
        {'rope_type': 'default', 'rope_theta': 10000000, 'partial_rotary_factor': .25,
         'mrope_section': [11, 11, 10], 'mrope_interleaved': True}}}
    (root / 'config.json').write_text(json.dumps(cfg))
    for name in [f'model-{i:05d}-of-00007.safetensors' for i in range(1, 8)] + ['ngram_embedding.safetensors', 'tokenizer.json']:
        (root / name).write_bytes(b'fixture')


class Qwen38FNEXL3Tests(unittest.TestCase):
    def test_sc_view_replaces_ng8_and_keeps_both_originals(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            original = base / 'original'
            donor = base / 'donor'
            checkpoint(original)
            checkpoint(donor)
            for path in list(original.glob('model-*.safetensors')):
                path.unlink()
            for i in range(1, 7):
                (original / f'model-{i:05d}-of-00006.safetensors').write_bytes(b'sc268')
            (original / sc.NG6).write_bytes(b'ng8')
            (donor / sc.NG6).write_bytes(b'ng6')
            old_view = launch.prepare_runtime(donor, base / 'runtime')
            view = launch.prepare_runtime(original, base / 'runtime', ng6=donor)
            self.assertNotEqual(old_view, view)
            self.assertEqual((view / sc.NG6).resolve(), donor / sc.NG6)
            self.assertEqual((view / sc.NG6).read_bytes(), b'ng6')
            self.assertEqual((original / sc.NG6).read_bytes(), b'ng8')
            self.assertEqual(len(list(view.glob('model-*.safetensors'))), 6)
            (original / sc.NG6).unlink()
            launch.prepare_runtime(original, base / 'runtime', ng6=donor)
            self.assertEqual((old_view / sc.NG6).read_bytes(), b'ng6')
            (donor / sc.NG6).unlink()
            with self.assertRaises(RuntimeError):
                launch.prepare_runtime(original, base / 'runtime', ng6=donor)

    def test_mtp_overlay_is_strict_and_scoped_to_the_draft(self):
        def tensors(bits):
            data = {f'mtp.norm.{i}': {'shape': [2560], 'dtype': 'F16'} for i in range(sc.MTP_COUNT - 1)}
            data['mtp.mlp.experts.1.down_proj.trellis'] = {'shape': [40, 160, bits * 16], 'dtype': 'I16'}
            data['model.language_model.layers.47.other'] = {'shape': [3], 'dtype': 'F32'}
            return data
        original, donor = tensors(2.5), tensors(4)
        overlay = sc.mtp_overlay(original, donor)
        self.assertEqual(len(overlay), sc.MTP_COUNT)
        self.assertTrue(all(k.startswith('mtp.') for k in overlay))
        donor['mtp.norm.0']['shape'] = [2559]
        with self.assertRaises(ValueError):
            sc.mtp_overlay(original, donor)
        with self.assertRaises(ValueError):
            sc.mtp_overlay(original, tensors(3))
        with self.assertRaises(ValueError):
            sc.mtp_overlay(original, {})

    def test_loaded_draft_and_ngram_must_match_selected_profile(self):
        widths = [5] * 512 + [12]
        device_array = SimpleNamespace(tolist=lambda: widths)
        ex = SimpleNamespace(count=513, gate_k2=device_array, up_k2=device_array, down_k2=device_array)
        layer = SimpleNamespace(index=-1, moe=SimpleNamespace(experts=ex))
        table = SimpleNamespace(bits=6, rows=320001536, dh=160)
        trunk = SimpleNamespace(ple=SimpleNamespace(table=table))
        weights = SimpleNamespace(cfg=SimpleNamespace(experts=512), mtp=SimpleNamespace(layer=layer),
                                  layers=[trunk, SimpleNamespace(ple=None)])
        self.assertEqual(sc.verify_loaded(weights, False)['mtp_bits'], 2.5)
        with self.assertRaises(RuntimeError):
            sc.verify_loaded(weights, True)
        widths[:512] = [8] * 512
        self.assertEqual(sc.verify_loaded(weights, True)['mtp_bits'], 4)
        widths[120] = 5
        with self.assertRaises(RuntimeError):
            sc.verify_loaded(weights, True)
        widths[120] = 8
        table.bits = 8
        with self.assertRaises(RuntimeError):
            sc.verify_loaded(weights, True)

    def test_invalid_control_vector_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'vector.gguf'
            for size in (1, 483520):
                path.write_bytes(bytes(size))
                with self.assertRaises(ValueError):
                    sc.direction(path)

    def test_yarn_view_preserves_original_files_and_rope_sections(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory);source = base / 'original';checkpoint(source)
            original = (source / 'config.json').read_bytes()
            path = launch.prepare_runtime(source, base / 'runtime')
            view = base / 'runtime/model-yarn4'
            cfg = json.loads((view / 'config.json').read_text());rope = cfg['text_config']['rope_parameters']
            self.assertEqual(cfg['max_position_embeddings'], 1048576)
            self.assertEqual(rope['factor'], 4)
            self.assertEqual(rope['original_max_position_embeddings'], 262144)
            self.assertEqual(rope['mrope_section'], [11, 11, 10])
            self.assertEqual(rope['partial_rotary_factor'], .25)
            self.assertEqual((source / 'config.json').read_bytes(), original)
            self.assertEqual((view / 'ngram_embedding.safetensors').resolve(), (source / 'ngram_embedding.safetensors').resolve())
            self.assertTrue(path.is_dir())
            launch.prepare_runtime(source, base / 'runtime')
            with self.assertRaises(ValueError):launch.prepare_runtime(source, base / 'other', 2097152)

    def test_incomplete_checkpoint_and_unexpected_view_file_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory);source = base / 'original';checkpoint(source)
            view = launch.prepare_runtime(source, base / 'runtime')
            target = view / 'tokenizer.json';target.unlink();target.write_text('user data')
            with self.assertRaises(RuntimeError):launch.prepare_runtime(source, base / 'runtime')
            self.assertEqual(target.read_text(), 'user data')
            (source / 'ngram_embedding.safetensors').unlink()
            with self.assertRaises(RuntimeError):launch.prepare_runtime(source, base / 'missing')

    @unittest.skipUnless(os.name == 'posix', 'Linux runtime lock')
    def test_restart_recovers_stale_build_lock_without_stealing_live_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory);locks = cache / 'torch-extensions/fixture';locks.mkdir(parents=True)
            stale = locks / 'lock';stale.touch()
            first = launch.acquire_runtime(cache)
            self.assertFalse(stale.exists())
            stale.touch()
            try:
                with self.assertRaises(RuntimeError):launch.acquire_runtime(cache)
                self.assertTrue(stale.exists())
            finally:first.close()
            with launch.acquire_runtime(cache):self.assertFalse(stale.exists())


if __name__ == '__main__':unittest.main()
