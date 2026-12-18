import hashlib
import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

src = Path(__file__).resolve().parents[2] / 'internal/orchestrator/assets/model-prepare/prepare.py'
spec = importlib.util.spec_from_file_location('prepare', src)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def checkpoint(root):
    root.mkdir(parents=True, exist_ok=True)
    (root/'config.json').write_text('{}')
    header=json.dumps({'w':{'dtype':'F32','shape':[1],'data_offsets':[0,4]}}).encode()
    (root/'model.safetensors').write_bytes(struct.pack('<Q',len(header))+header+b'1234')
    (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'w':'model.safetensors'}}))


class PreparationTests(unittest.TestCase):
    def test_empty_download_then_reuse_without_network_or_local_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'model';item={'repo':'test/model','path':str(root)};calls=[]
            def download(**kwargs):
                calls.append(kwargs);checkpoint(Path(kwargs['local_dir']))
            with patch.dict('sys.modules',{'huggingface_hub':SimpleNamespace(snapshot_download=download,hf_hub_download=download)}):
                mod.prepare(item,'token')
                self.assertTrue(mod.complete(root,item))
                mod.prepare(item,'token')
                self.assertEqual(len(calls),1)
    def test_missing_truncated_and_escaping_shards_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);checkpoint(root)
            self.assertTrue(mod.complete(root,{}))
            data=(root/'model.safetensors').read_bytes()
            (root/'model.safetensors').write_bytes(data[:-1])
            self.assertFalse(mod.complete(root,{}))
            checkpoint(root)
            (root/'model.safetensors.index.json').write_text('{"weight_map":{"w":"../outside"}}')
            self.assertFalse(mod.complete(root,{}))
            (root/'model.safetensors.index.json').write_text('{"weight_map":{"w":"missing"}}')
            self.assertFalse(mod.complete(root,{}))
    def test_pinned_flat_release_rejects_complete_old_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);checkpoint(root)
            expected=hashlib.sha256((root/'config.json').read_bytes()).hexdigest()
            item={'repo':'test/model','revision':'d'*40,'path':str(root),'sha256':{'config.json':expected}}
            (root/'config.json').write_text('{"old":true}')
            self.assertTrue(mod.complete(root,{}))
            self.assertFalse(mod.complete(root,item))
            calls=[]
            def download(**kw):calls.append(kw);checkpoint(Path(kw['local_dir']))
            with patch.dict('sys.modules',{'huggingface_hub':SimpleNamespace(snapshot_download=download,hf_hub_download=download)}):
                mod.prepare(item,'')
                self.assertEqual(calls[0]['revision'],'d'*40)
                self.assertTrue(mod.complete(root,item))
                mod.prepare(item,'')
                self.assertEqual(len(calls),1)

    def test_gguf_magic_required(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'a.gguf';item={'files':['a.gguf']}
            p.write_bytes(b'error page');self.assertFalse(mod.complete(root,item))
            p.write_bytes(b'GGUFdata');self.assertTrue(mod.complete(root,item))

    def test_hub_subset_reuses_table_and_repairs_only_the_truncated_shard(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            checkpoint(root)
            table = root / 'ngram_embedding.safetensors'
            table.write_bytes((root / 'model.safetensors').read_bytes())
            (root / 'model.safetensors').write_bytes(b'truncated')
            item = {'repo': 'test/donor', 'revision': 'e' * 40, 'path': str(root),
                    'hub_cache': True, 'files': [table.name, 'model.safetensors']}
            calls = []

            def download(**kwargs):
                calls.append(kwargs)
                (root / kwargs['filename']).write_bytes(table.read_bytes())

            api = SimpleNamespace(snapshot_download=lambda **kw: self.fail('full repo download'),
                                  hf_hub_download=download)
            with patch.dict('sys.modules', {'huggingface_hub': api}):
                self.assertFalse(mod.complete(root, item))
                mod.prepare(item, '')
                mod.prepare(item, '')
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]['filename'], 'model.safetensors')
                self.assertEqual(calls[0]['cache_dir'], '/hf/hub')
                self.assertNotIn('local_dir', calls[0])
                self.assertTrue(calls[0]['force_download'])
                self.assertTrue(mod.complete(root, item))
                with self.assertRaises(ValueError):
                    mod.prepare({**item, 'files': ['../bad']}, '')
                self.assertEqual(len(calls), 1)

    def test_nested_fp4_local_shards_and_release_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);checkpoint(root)
            (root/'tensors').mkdir();(root/'qualification').mkdir()
            (root/'model.safetensors').rename(root/'tensors/model.safetensors')
            index=root/'model.safetensors.index.json'
            index.write_text(json.dumps({'weight_map':{'w':'tensors/model.safetensors'}}))
            receipt=root/'qualification/build-transfer-manifest.json';receipt.write_text('{"verified":true}')
            item={'path':str(root),'repo':'test/fp4','local_only':True,'sha256':{
                'qualification/build-transfer-manifest.json':hashlib.sha256(receipt.read_bytes()).hexdigest()}}
            with patch.dict('sys.modules',{'huggingface_hub':None}):
                mod.prepare(item,'')
            self.assertTrue(mod.complete(root,item))
            data=(root/'tensors/model.safetensors').read_bytes()
            (root/'tensors/model.safetensors').write_bytes(data[:-1])
            self.assertFalse(mod.complete(root,item))
            with self.assertRaisesRegex(RuntimeError,'Local-only'):
                mod.prepare(item,'')
            (root/'tensors/model.safetensors').write_bytes(data)
            for unsafe in ['/model.safetensors','../model.safetensors','tensors/../model.safetensors',
                           'tensors//model.safetensors','./tensors/model.safetensors',
                           'C:/model.safetensors','tensors\\model.safetensors']:
                with self.subTest(path=unsafe):
                    index.write_text(json.dumps({'weight_map':{'w':unsafe}}))
                    self.assertFalse(mod.complete(root,item))

if __name__=='__main__':unittest.main()
