"""Opt-in actual Docu Extra boundary exports; checks all authored text."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import threading
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

p=argparse.ArgumentParser();p.add_argument('--endpoint',default='http://127.0.0.1:18956');p.add_argument('--output',required=True);p.add_argument('--container',default='sparktalk-docu-capacity');p.add_argument('--formats',default='docx,pdf');a=p.parse_args()
root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
paragraphs=[]
phrase='긴 문서의 원문은 누락 없이 보존되어야 합니다. 값 12.5와 부정 표현을 유지합니다. '
for i in range(4000):
 prefix=f'BEGIN_{i:06d} ';suffix=f' END_{i:06d}'
 body=(phrase*30)[:998-len(prefix)-len(suffix)]
 paragraphs.append(prefix+body+suffix)
text='\n\n'.join(paragraphs)+'끝.'
assert len(text)==4_000_000
normalize=lambda value:re.sub(r'\s+','',value)
expected=hashlib.sha256(normalize(text).encode()).hexdigest()
results=json.loads((root/'result.json').read_text()) if (root/'result.json').exists() else []
for fmt in a.formats.split(','):
 samples=[];stop=threading.Event()
 def monitor():
  while not stop.is_set():
   r=subprocess.run(['docker','exec',a.container,'cat','/sys/fs/cgroup/memory.current'],capture_output=True,text=True)
   if r.returncode==0:
    try:samples.append(int(r.stdout))
    except ValueError:pass
   stop.wait(1)
 thread=threading.Thread(target=monitor,daemon=True);thread.start();started=time.monotonic()
 try:
  body=json.dumps({'format':fmt,'text':text},ensure_ascii=False).encode()
  req=urllib.request.Request(a.endpoint+'/v1/documents/text',data=body,headers={'Content-Type':'application/json'})
  with urllib.request.urlopen(req,timeout=920) as response:result=json.load(response)
 finally:stop.set();thread.join(timeout=3)
 item=next(f for f in result['files'] if f['name']=='document.'+fmt)
 data=base64.b64decode(item['data'],validate=True);path=root/('boundary.'+fmt);path.write_bytes(data)
 if fmt=='docx':
  with zipfile.ZipFile(io.BytesIO(data)) as archive:document=ET.fromstring(archive.read('word/document.xml'))
  recovered=''.join(e.text or '' for e in document.iter('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t'))
 elif fmt=='hwpx':
  with zipfile.ZipFile(io.BytesIO(data)) as archive:
   recovered=''.join(e.text or '' for name in sorted(archive.namelist()) if re.fullmatch(r'Contents/section[0-9]+\.xml',name) for e in ET.fromstring(archive.read(name)).iter() if e.tag.endswith('}t'))
 elif fmt=='hwp':
  script=r"""
const CFB=require('cfb'),z=require('node:zlib'),fs=require('node:fs');
const c=CFB.read(fs.readFileSync(0),{type:'buffer'});
const flags=CFB.find(c,'FileHeader').content.readUInt32LE(36);
const sections=c.FullPaths.filter(x=>/BodyText\/Section[0-9]+$/.test(x))
  .sort((a,b)=>Number(a.match(/Section(\d+)$/)[1])-Number(b.match(/Section(\d+)$/)[1]));
if(!sections.length)throw Error('Missing HWP body sections');
const text=[];
for(const name of sections){
 let b=CFB.find(c,name).content;
 if(flags&1)b=z.inflateRawSync(b);
 for(let p=0;p<b.length;){
  if(p+4>b.length)throw Error('Truncated HWP record header');
  const h=b.readUInt32LE(p);p+=4;
  let n=h>>>20;
  if(n===4095){if(p+4>b.length)throw Error('Truncated HWP record size');n=b.readUInt32LE(p);p+=4;}
  if(p+n>b.length)throw Error('Truncated HWP record');
  if((h&1023)===67){
   if(n%2)throw Error('Odd HWP text length');
   const end=p+n;
   for(let q=p;q<end;){
    const ch=b.readUInt16LE(q);
    // Inline and extended controls occupy eight UTF-16 code units,
    // including their payload. That payload is not authored text.
    if(ch>=1&&ch<=23&&ch!==10&&ch!==13){
     if(q+16>end)throw Error('Truncated HWP text control');
     if(ch===9)text.push('\t');
     q+=16;
    }else{
     if(ch>=32)text.push(String.fromCharCode(ch));
     else if(ch===10||ch===13)text.push('\n');
     else if(ch===24)text.push('-');
     else if(ch===30||ch===31)text.push(' ');
     q+=2;
    }
   }
  }
  p+=n;
 }
}
process.stdout.write(text.join(''));
"""
  recovered=subprocess.run(['docker','exec','-i',a.container,'node','-e',script],input=data,capture_output=True,check=True).stdout.decode()
 else:
  subprocess.run(['pdftotext','-enc','UTF-8','-raw',str(path),str(root/'boundary-pdf.txt')],check=True)
  recovered=(root/'boundary-pdf.txt').read_text();recovered=re.sub(r'(?m)^\s*\d+\s*/\s*\d+\s*$','',recovered)
 for i in range(4000):
  for marker in (f'BEGIN_{i:06d}',f'END_{i:06d}'):
   if recovered.count(marker)!=1:raise AssertionError(f'{fmt}: missing or duplicated {marker}')
 actual=hashlib.sha256(normalize(recovered).encode()).hexdigest()
 if actual!=expected:
  wanted=normalize(text);got=normalize(recovered)
  first=next((i for i,(x,y) in enumerate(zip(wanted,got)) if x!=y),min(len(wanted),len(got)))
  raise AssertionError(f'{fmt}: text mismatch at {first}; expected {wanted[first:first+60]!r}, got {got[first:first+60]!r}')
 row={'format':fmt,'status':'passed','source_characters':len(text),'source_utf8_bytes':len(text.encode()),'markers_verified':8000,'normalized_text_sha256':actual,'output_bytes':len(data),'elapsed_seconds':time.monotonic()-started,'sampled_container_peak_bytes':max(samples,default=0),'returned_files':[f['name'] for f in result['files']]}
 results.append(row);(root/'result.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n');print(json.dumps(row,ensure_ascii=False),flush=True)
