"""Job-scoped, pinned Unlimited Q8 server. No network downloads during OCR."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from .gpu_inference import Prediction
from .store import digest_file
from .unlimited_format import parse_pages

SPEC = json.loads(Path(__file__).with_name('llama_model.json').read_text())


class LlamaRecognizer:
    def __init__(self, cache=None):
        self.repo=SPEC['repo'];self.revision=SPEC['revision'];self.family='unlimited';self.process=None
        self.log=tempfile.TemporaryFile(mode='w+b')
        root=Path(cache or os.environ.get('HF_HUB_CACHE','/models/hub'))
        folder=root/('models--'+self.repo.replace('/','--'))/'snapshots'/self.revision
        started=time.monotonic()
        try:
            for item in SPEC['files']:
                path=folder/item['name']
                if not path.is_file() or path.stat().st_size!=item['bytes'] or digest_file(path)!=item['sha256']:
                    raise ValueError('missing/corrupt pinned OCR model: '+item['name']+'; prepare the model before starting extraction')
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
            self.url=f'http://127.0.0.1:{port}'
            binary=os.environ.get('DIGITIZER_LLAMA_SERVER','/opt/llama/bin/llama-server')
            command=[binary,'-m',str(folder/SPEC['model_file']),'--mmproj',str(folder/SPEC['projector_file']),
                     '--device','CUDA0','-ngl','99','-np','1','-c',str(SPEC['context']),
                     '--fit','off','--no-context-shift','--host','127.0.0.1','--port',str(port),'--jinja','--temp','0','--special',
                     '--threads',os.environ.get('OMP_NUM_THREADS','4'),'--verbosity','1']
            # Same process group as the CLI worker, plus parent-death protection
            # if the worker alone is killed or crashes.
            self.process=subprocess.Popen([sys.executable,'-m','document_digitizer.llama_inference','--exec',str(os.getpid()),*command],
                                           stdout=self.log,stderr=subprocess.STDOUT)
            deadline=time.monotonic()+120
            while time.monotonic()<deadline:
                if self.process.poll() is not None:
                    raise RuntimeError('llama.cpp failed to load: '+self.log_tail())
                try:
                    with urllib.request.urlopen(self.url+'/health',timeout=1) as response:
                        if response.status==200:break
                except (OSError,urllib.error.URLError):pass
                time.sleep(.1)
            else:raise TimeoutError('llama.cpp startup exceeded 120 seconds')
            self.metadata={'repo':self.repo,'revision':self.revision,'backend':'llama.cpp','precision':'Q8_0 + F16 projector',
                           'device':'CUDA0','vision_cpu_fallback':'qualified CUDA-unsupported vision operators may run on CPU',
                           'llama_commit':SPEC['llama_commit'],'patch_sha256':SPEC['patch_sha256'],'load_seconds':time.monotonic()-started,
                           'adapter_sha256':hashlib.sha256(b''.join(Path(__file__).with_name(n).read_bytes() for n in ('llama_inference.py','llama_model.json','unlimited_format.py'))).hexdigest()}
        except BaseException:
            self.close();raise

    def prompt(self,kind='text',structured=False):return '<PAGE><image>Multi page parsing.'

    def log_tail(self):
        self.log.seek(0,2);size=self.log.tell();self.log.seek(max(0,size-4096))
        return self.log.read().decode('utf-8',errors='replace')[-2000:]

    def infer(self,image,*,kind='page',structured=True,max_new_tokens=8192,timeout=300):
        started=time.monotonic();buffer=io.BytesIO();image.convert('RGB').save(buffer,format='PNG')
        content=[{'type':'text','text':'<PAGE>'},{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()}},
                 {'type':'text','text':'Multi page parsing.'}]
        body={'messages':[{'role':'user','content':content}],'temperature':0,'seed':0,'max_tokens':max_new_tokens,'cache_prompt':False}
        request=urllib.request.Request(self.url+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(request,timeout=timeout) as response:
                data=response.read(4*1024*1024+1)
            if len(data)>4*1024*1024:raise ValueError('OCR response exceeds page output limit')
            response=json.loads(data);choice=response['choices'][0];raw=choice['message']['content']
            if choice['finish_reason']!='stop':raise ValueError('OCR page output truncated; checkpoint was not committed')
            regions=parse_pages(raw,[image.size])[0]
            if not regions:
                regions=[{'bbox':[0,0,*image.size],'category':'unrecognized','text':''}]
            elapsed=time.monotonic()-started
            usage=response.get('usage',{})
            return Prediction(raw,self.repo,self.revision,elapsed,usage.get('completion_tokens',0),usage.get('prompt_tokens',0),
                              False,elapsed>timeout,0,0,image.size,'single_gundam',regions)
        except (OSError,urllib.error.URLError) as exc:
            self.close()
            raise RuntimeError('OCR transport/timeout failure; resume the uncommitted page') from exc

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
            self.process=None
        if not self.log.closed:self.log.close()


def exec_child():
    import ctypes
    import signal
    parent=int(sys.argv[2])
    if ctypes.CDLL(None).prctl(1,signal.SIGKILL)!=0 or os.getppid()!=parent:
        raise SystemExit('OCR parent exited before server launch')
    os.execvpe(sys.argv[3],sys.argv[3:],os.environ)


if __name__=='__main__':
    if len(sys.argv)<4 or sys.argv[1]!='--exec':raise SystemExit('internal worker launcher')
    exec_child()
