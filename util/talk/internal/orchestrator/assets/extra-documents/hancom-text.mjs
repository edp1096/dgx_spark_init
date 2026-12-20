import {exportHwpx} from './hwpx-validation.mjs';
// Bulk plain-text export avoids thousands of incremental document edit calls.
// Use the qualified engine's small template for section/style declarations;
// only authored plain paragraphs are expanded into the standard HWPX XML.
import fs from 'node:fs/promises';
import path from 'node:path';
import JSZip from 'jszip';
import {HwpDocument} from '@rhwp/core';
import {renderHancom} from './hancom.mjs';
const firstMarker='SPARKTALK_FIRST_TEXT_SENTINEL';
const bodyMarker='SPARKTALK_BODY_TEXT_SENTINEL';
function escaped(text){if(/[\u0000-\u0008\u000B\u000C\u000E-\u001F]/u.test(text))throw Error('Unsupported XML control character in Hancom text');return text.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replace(/\r\n|\r|\n/g,'<hp:lineBreak/>').replaceAll('\t','<hp:tab width="0" leader="0" type="1"/>');}
function numbered(paragraph,index){return paragraph.replace(/(<hp:p\b[^>]*\bid=")[^"]*"/,(_,prefix)=>prefix+index+'"');}
export async function renderLongHancomText(input,dir){
 const template=await renderHancom({format:'hwpx',title:input.title,sections:[{paragraphs:[firstMarker,bodyMarker]}]},dir);
 const zip=await JSZip.loadAsync(Buffer.from(template.file.data,'base64'));
 const original=await zip.file('Contents/section0.xml').async('string');
 const paragraphs=[...original.matchAll(/<hp:p\b[^>]*>[\s\S]*?<\/hp:p>/g)];
 const first=paragraphs[input.title?1:0],body=paragraphs.at(-1);
 if(!first?.[0].includes(firstMarker)||!body?.[0].includes(bodyMarker)||paragraphs.length!==(input.title?3:2))throw Error('Unexpected Hancom text template');
 const content=input.sections.flatMap(section=>section.paragraphs);
 const heading=input.title?paragraphs[0][0]:'';
 let index=input.title?1:0;
 const output=[original.slice(0,paragraphs[0].index),heading];
 for(const [i,text] of content.entries())output.push(numbered((i===0?first[0]:body[0]).replace(i===0?firstMarker:bodyMarker,()=>escaped(text)),index++));
 output.push(original.slice(paragraphs.at(-1).index+paragraphs.at(-1)[0].length));
 zip.file('Contents/section0.xml',output.join(''));
 let bytes=await exportHwpx(zip);
 let text=(input.title?input.title+'\n\n':'')+content.join('\n\n');
 if(input.format==='hwp'){
  const doc=new HwpDocument(bytes);
  try{bytes=doc.exportHwp();text=JSON.parse(doc.getTextFileUnicode());}finally{doc.free();}
 }
 if(!bytes.length||bytes.length>24*1024*1024)throw Error('Invalid Hancom document size');
 await fs.writeFile(path.join(dir,'document.'+input.format),bytes);
 return {files:[{name:'document.'+input.format,mime:input.format==='hwp'?'application/x-hwp':'application/vnd.hancom.hwpx',data:Buffer.from(bytes).toString('base64')}],text};
}
