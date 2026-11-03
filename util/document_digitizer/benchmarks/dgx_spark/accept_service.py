"""Exercise a disposable GPU service; no application server is restarted."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import time
import subprocess
from urllib.parse import quote
import uuid


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--jobs-root',required=True);p.add_argument('--output',required=True);p.add_argument('--port',type=int,default=8697);p.add_argument('--restart-container',default='');a=p.parse_args()
    if a.restart_container and not a.restart_container.startswith('dgx-ocr-accept-'):raise ValueError('restart only disposable qualification containers')
    source=Path(a.source);root=Path(a.jobs_root);owner=uuid.uuid4().hex;job='accept-'+uuid.uuid4().hex[:12];cancel_job=job+'-cancel';broken=job+'-broken'
    def request(method,path,body=None,expected=200,identity=owner):
        connection=http.client.HTTPConnection('127.0.0.1',a.port,timeout=60)
        connection.request(method,path,body=body,headers={'X-Document-Owner':identity})
        response=connection.getresponse();data=response.read();connection.close()
        if response.status!=expected:raise RuntimeError(f'{method} {path}: HTTP {response.status}: {data[:1000]!r}')
        return json.loads(data)
    def upload(identifier):
        connection=http.client.HTTPConnection('127.0.0.1',a.port,timeout=120)
        connection.putrequest('POST',f'/v1/jobs/{identifier}?language=en&filename='+quote(source.name))
        connection.putheader('X-Document-Owner',owner);connection.putheader('Content-Length',source.stat().st_size);connection.endheaders()
        with source.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b''):connection.send(chunk)
        response=connection.getresponse();data=response.read();connection.close()
        if response.status!=200:raise RuntimeError(f'upload HTTP {response.status}: {data[:1000]!r}')
        return json.loads(data)
    def status(identifier=job):return request('GET',f'/v1/jobs/{identifier}')
    def wait_for(predicate,timeout=120):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            state=status()
            if state['status']=='failed':raise RuntimeError(state.get('error','extraction failed'))
            if predicate(state):return state
            time.sleep(.5)
        raise TimeoutError('expected job state was not reached')
    started=time.monotonic()
    ready=started+60
    while time.monotonic()<ready:
        try:
            if request('GET','/health')['status']=='ok':break
        except (OSError,http.client.HTTPException):pass
        time.sleep(.2)
    else:raise TimeoutError('service did not become healthy')
    # Disconnect in the middle of an upload; no job/worker may be published.
    connection=http.client.HTTPConnection('127.0.0.1',a.port,timeout=10)
    connection.putrequest('POST',f'/v1/jobs/{broken}?filename=broken.pdf');connection.putheader('X-Document-Owner',owner);connection.putheader('Content-Length','2048');connection.endheaders();connection.send(b'%PDF-');connection.close()
    time.sleep(.2)
    assert not (root/broken/'job.json').exists()
    first=upload(job);assert first['ocr_engine']=='gpu'
    request('GET',f'/v1/jobs/{job}',expected=404,identity='b'*32)
    repeat=upload(job);assert repeat['id']==first['id']
    wait_for(lambda s:s.get('completed_pages',0)>=1,timeout=600)
    request('POST',f'/v1/jobs/{job}/pause')
    paused=wait_for(lambda s:s['status']=='paused',timeout=120)
    checkpoint=root/job/'output/manifest.json';before=json.loads(checkpoint.read_text())['pages']
    assert request('GET','/health')['active']==0
    canceled=upload(cancel_job);assert canceled['ocr_engine']=='gpu'
    request('POST',f'/v1/jobs/{cancel_job}/cancel')
    deadline=time.monotonic()+120
    while request('GET','/health')['active'] and time.monotonic()<deadline:time.sleep(.25)
    assert request('GET','/health')['active']==0
    request('POST',f'/v1/jobs/{cancel_job}/resume',expected=400)
    request('POST',f'/v1/jobs/{job}/resume')
    deadline=time.monotonic()+7200;last=-1;rss_peak=0;host_available_min=None;restarted=False
    while time.monotonic()<deadline:
        state=status();completed=state.get('completed_pages',0)
        for path in Path('/proc').glob('[0-9]*/cmdline'):
            try:
                command=path.read_bytes()
                if b'document_digitizer\x00' not in command:continue
                fields=dict(line.split(':',1) for line in path.with_name('status').read_text().splitlines() if ':' in line)
                rss_peak=max(rss_peak,int(fields.get('VmHWM','0 kB').split()[0])*1024)
            except (FileNotFoundError,PermissionError,ProcessLookupError):pass
        memory=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
        available=int(memory['MemAvailable'].split()[0])*1024;host_available_min=available if host_available_min is None else min(available,host_available_min)
        if completed!=last:
            print(json.dumps({'completed_pages':completed,'total_pages':state.get('total_pages'),'status':state['status'],'elapsed_seconds':round(time.monotonic()-started,1)}),flush=True);last=completed
        if state['status']=='failed':raise RuntimeError(state.get('error','extraction failed'))
        if a.restart_container and not restarted and state['status']=='running' and completed>=3:
            saved=json.loads(checkpoint.read_text())['pages']
            subprocess.run(['docker','kill','--signal','KILL',a.restart_container],check=True,stdout=subprocess.DEVNULL)
            subprocess.run(['docker','start',a.restart_container],check=True,stdout=subprocess.DEVNULL)
            ready=time.monotonic()+60
            while time.monotonic()<ready:
                try:
                    if request('GET','/health')['status']=='ok':break
                except (OSError,http.client.HTTPException):pass
                time.sleep(.2)
            recovered=status()
            assert recovered['status']=='paused' and recovered['restart_pending']
            recovered_pages=json.loads(checkpoint.read_text())['pages']
            assert all(recovered_pages[k]==v for k,v in saved.items())
            request('POST',f'/v1/jobs/{job}/resume');restarted=True
            print(json.dumps({'restart_recovery':'passed','saved_pages':len(saved)}),flush=True)
            continue
        if state['status']=='completed':break
        time.sleep(1)
    else:raise TimeoutError('full document did not complete')
    after=json.loads(checkpoint.read_text())
    assert after['complete_source'] and all(after['pages'][key]==value for key,value in before.items())
    assert request('GET','/health')['active']==0
    zip_path=root/job/'output/document.zip';expected=hashlib.sha256()
    with zip_path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):expected.update(chunk)
    connection=http.client.HTTPConnection('127.0.0.1',a.port,timeout=120);connection.request('GET',f'/v1/jobs/{job}/document.zip',headers={'X-Document-Owner':owner})
    response=connection.getresponse();assert response.status==200;received=hashlib.sha256();received_bytes=0
    for chunk in iter(lambda:response.read(1024*1024),b''):received.update(chunk);received_bytes+=len(chunk)
    connection.close();assert received.hexdigest()==expected.hexdigest() and received_bytes==zip_path.stat().st_size
    report={'status':'passed','job_id':job,'source_pages':after['source']['page_count'],'complete_source':after['complete_source'],
        'checks':['interrupted_upload','owner_isolation','idempotent_upload','pause_releases_worker','cancel_is_immutable','resume_keeps_committed_page_hashes','full_document','download_hash','idle_after_completion'],
        'paused_after_pages':paused['completed_pages'],'elapsed_seconds':time.monotonic()-started,'observed_worker_peak_rss_bytes':rss_peak,
        'observed_host_available_min_bytes':host_available_min,'zip_path':str(zip_path),'zip_bytes':received_bytes,'zip_sha256':received.hexdigest(),'settings':after['settings']}
    if a.restart_container:
        assert restarted
        report['checks'].append('container_crash_restart_keeps_checkpoints')
    Path(a.output).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
