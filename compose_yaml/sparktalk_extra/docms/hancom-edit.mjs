// Whole-run preflight and atomic field filling, adapted from OpenDocs,
// HwpForge and kordoc-ai. Original bytes are never overwritten.
import {createHash} from 'node:crypto';
import {HwpDocument} from '@rhwp/core';
import {ready} from './hancom.mjs';
import {validateEdits} from './guard.mjs';
import {openHwp} from './hwp-records.mjs';
import {openHwpx} from './hwpx-patch.mjs';
import {assertSameNumbers} from './numbers.mjs';

async function inspect(bytes,format) {
  const segments=[], setters=[];
  let chars=0;
  const add=(s,set)=>{
    chars+=s.text.length;
    if(chars>4000000 || segments.length>=100000) throw Error('Hancom editing limit exceeded');
    segments.push({id:'s'+segments.length,...s});
    setters.push(set);
  };
  const write=format==='hwp'?openHwp(bytes,add):await openHwpx(bytes,add);
  const names=new Set(),duplicates=new Set();
  for(const {name} of segments)if(name){
    if(names.has(name))duplicates.add(name);
    names.add(name);
  }
  for(const s of segments)if(duplicates.has(s.name))s.locked=true;
  const revision=createHash('sha256').update(bytes).digest('hex');
  return {segments,setters,revision,write};
}

export async function editHancom({action,format,data,revision,edits}) {
  if(!['hwp','hwpx'].includes(format) || typeof data!=='string' || !data || data.length>28<<20)
    throw Error('Invalid Hancom input');
  const bytes=Buffer.from(data,'base64');
  if(bytes.toString('base64')!==data)throw Error('Invalid base64');
  await ready();
  const source=await inspect(bytes,format);
  const {segments,setters}=source;
  if(action==='inspect')return {revision:source.revision,segments};
  if(!['translate','fill','edit'].includes(action) || !Array.isArray(edits) || !edits.length)
    throw Error('No edits');
  const updated=validateEdits(segments,edits,source.revision,revision);
  const selected=new Set(edits.map(e=>e.id));
  let changed=0;
  for(const [i,s] of segments.entries()){
    const value=updated[i].text;
    if(action==='translate' && !s.locked && s.text.trim() && !selected.has(s.id))
      throw Error('Missing translation for '+s.id);
    if(!selected.has(s.id))continue;
    if(action==='fill' && !s.name)throw Error('Not a named field');
    if(value===s.text)continue;
    if(value.length>64000 || !value.trim() || /[\x00-\x1f]/.test(value))throw Error('Invalid single-run edit');
    if(action==='translate')assertSameNumbers(s.text,value);
    setters[i](value);
    changed++;
  }
  if(!changed)throw Error('No changes to save');
  const result=await source.write();
  if(result.length>24<<20)throw Error('Edited file too large');
  const saved=await inspect(result,format);
  if(saved.segments.length!==updated.length || saved.segments.some((s,i)=>
      s.id!==updated[i].id || s.text!==updated[i].text || (segments[i].name && segments[i].text && s.name!==segments[i].name)))throw Error('Edited content failed roundtrip');
  const doc=new HwpDocument(result);
  try{
    const page_count=doc.pageCount();
    if(page_count<1)throw Error('Cannot reopen edited document');
    return {changed,page_count,revision:saved.revision,locked:segments.filter(s=>s.locked).length,
      text:JSON.parse(doc.getTextFileUnicode()),files:[{name:'document.'+format,
        mime:format==='hwp'?'application/x-hwp':'application/vnd.hancom.hwpx',data:result.toString('base64')}]};
  }finally{doc.free();}
}
