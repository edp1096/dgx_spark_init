import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

from document_digitizer.service import Jobs
from document_digitizer.store import atomic_json


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.jobs = Jobs(self.directory.name, [sys.executable, '-c', 'import time; time.sleep(30)'])
        self.addCleanup(self.jobs.close)
        self.owner = 'a' * 32
        self.pdf = b'%PDF-fixture'

    def create(self, payload=None):
        payload = self.pdf if payload is None else payload
        return self.jobs.create('job1', self.owner, io.BytesIO(payload), len(payload), 'en', 'source.pdf')

    def test_identity_retry_and_ownership(self):
        first = self.create()
        self.assertEqual(first['id'], self.create()['id'])
        self.assertNotIn('owner', first)
        with self.assertRaises(FileNotFoundError):
            self.jobs.get('job1', 'b' * 32)
        with self.assertRaises(ValueError):
            self.create(b'%PDF-different')
        self.assertEqual((Path(self.directory.name)/'job1/input/source.pdf').read_bytes(), self.pdf)
        with self.assertRaises(ValueError):
            self.jobs.create('job1', self.owner, io.BytesIO(self.pdf), len(self.pdf), 'ko', 'source.pdf')

    def test_pause_resume_cancel(self):
        self.create()
        self.jobs.control('job1', self.owner, 'pause')
        deadline = time.monotonic() + 5
        while self.jobs.get('job1', self.owner)['status'] != 'paused' and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertEqual(self.jobs.get('job1', self.owner)['status'], 'paused')
        self.assertEqual(self.jobs.control('job1', self.owner, 'resume')['status'], 'running')
        self.jobs.control('job1', self.owner, 'cancel')
        self.assertEqual(self.jobs.get('job1', self.owner)['status'], 'canceled')
        with self.assertRaises(ValueError):
            self.jobs.control('job1', self.owner, 'resume')

    def test_interrupted_upload_does_not_publish_job(self):
        with self.assertRaises(ValueError):
            self.jobs.create('job1', self.owner, io.BytesIO(self.pdf), len(self.pdf)+10, 'en', 'source.pdf')
        self.assertFalse((Path(self.directory.name)/'job1/job.json').exists())
        self.assertFalse((Path(self.directory.name)/'job1/upload.partial').exists())
        self.assertEqual(self.create()['status'], 'running')

    def test_restart_preserves_checkpoint_and_pauses_job(self):
        root = Path(self.directory.name)
        atomic_json(root/'saved/job.json', {'id':'saved','owner':self.owner,'status':'running'})
        atomic_json(root/'saved/output/pages/000001.json', {'number':1})
        recovered = Jobs(root)
        self.assertEqual(recovered.get('saved', self.owner)['status'], 'paused')
        self.assertTrue(recovered.get('saved', self.owner)['restart_pending'])
        self.assertTrue((root/'saved/output/pages/000001.json').exists())

    def test_clean_service_stop_marks_only_running_jobs_for_recovery(self):
        self.create()
        self.jobs.close()
        job = self.jobs.get('job1', self.owner)
        self.assertEqual(job['status'], 'paused')
        self.assertTrue(job['restart_pending'])

class GPUServiceTests(unittest.TestCase):
    def test_gpu_capacity_and_saved_model_configuration(self):
        import os
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'DIGITIZER_ENGINE':'gpu','DIGITIZER_GPU_MODEL':'ATH-MaaS/OvisOCR3','DIGITIZER_GPU_PIPELINE':'structured'}), patch('document_digitizer.gpu_engine.available_memory',return_value=64*1024**3):
            jobs=Jobs(folder,[sys.executable,'-c','import time; time.sleep(30)'])
            try:
                payload=b'%PDF-fixture';owner='a'*32
                jobs.create('first',owner,io.BytesIO(payload),len(payload),'ko','source.pdf')
                saved=jobs.get('first',owner)
                self.assertEqual(saved['gpu_model'],'ATH-MaaS/OvisOCR3')
                self.assertEqual(saved['ocr_engine'],'gpu')
                self.assertEqual(jobs.health()['active'],1)
                self.assertTrue(jobs.health()['busy'])
                with self.assertRaisesRegex(ValueError,'capacity'):
                    jobs.create('second',owner,io.BytesIO(payload),len(payload),'en','source.pdf')
                self.assertFalse((Path(folder)/'second/job.json').exists())
            finally:jobs.close()

    def test_memory_admission_retains_a_resumable_job_without_starting_worker(self):
        import os
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'DIGITIZER_ENGINE':'gpu','DIGITIZER_GPU_MODEL':'ATH-MaaS/OvisOCR3'}), patch('document_digitizer.gpu_engine.available_memory',return_value=1024):
            jobs=Jobs(folder)
            try:
                payload=b'%PDF-fixture';owner='a'*32
                with self.assertRaisesRegex(ValueError,'shared RAM'):
                    jobs.create('first',owner,io.BytesIO(payload),len(payload),'en','source.pdf')
                self.assertEqual(jobs.get('first',owner)['status'],'paused')
                self.assertEqual(jobs.processes,{})
            finally:jobs.close()
