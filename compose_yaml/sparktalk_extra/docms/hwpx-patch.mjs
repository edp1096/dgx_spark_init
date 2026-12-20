// Preserve original XML outside text edits. Inspired by kordoc click-here.ts
// and HwpForge fill.rs. See THIRD_PARTY_NOTICES.md.
import JSZip from 'jszip';
import {SaxesParser} from 'saxes';
import {preflightZip} from './zip.mjs';

const escape = text => text.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
function requirePart(ok, detail) {
  if (!ok) throw Error('Unsupported HWPX: '+detail);
}

function scanSection(xml,add) {
  const parser = new SaxesParser(), stack=[], changes=[];
  let field=null, ctrlStart, textNode, locked=0;
  const cells=[], rows=[];
  parser.on('doctype',()=>requirePart(false,'DTD'));
  parser.on('opentag',({name,attributes:a,isSelfClosing})=>{
    const tag=name.split(':').pop(), pos=parser.position, start=xml.lastIndexOf('<',pos-1);
    const protect = ['1','true'].includes(a.lock) || ['1','true'].includes(a.protect) ||
      ['del','delete','editDelete','trackChange'].includes(tag);
    if(protect)locked++;
    stack.push({tag,protect});
    if(tag==='tr')rows.push({label:''});
    if(tag==='tc'){
      if(cells.length)cells.at(-1).complex=true;
      cells.push({text:'',runs:0,complex:!!locked});
    }
    if(cells.length){
      const cell=cells.at(-1);
      if(tag==='run')cell.runs++;
      if(['ctrl','pic','shape','fieldBegin','lineBreak','tab'].includes(tag))cell.complex=true;
      if(tag==='run' && !isSelfClosing)cell.prefix=name.slice(0,-3);
    }
    if(tag==='ctrl')ctrlStart=start;
    if(tag==='fieldBegin'){
      requirePart(!field,'nested field');
      field={id:a.id,name:a.type==='CLICK_HERE'?a.name:null,locked:!!locked||a.editable==='0'||a.editable==='false',
             begin:start,end:pos,nodes:[],prefix:name.slice(0,-tag.length)};
    }
    if(tag==='fieldEnd'){
      requirePart(field && a.beginIDRef===field.id,'unpaired field');
      const f=field;
      field=null;
      if(f.name){
        const insert=stack.at(-2)?.tag==='ctrl'?ctrlStart:start;
        add({name:f.name,text:f.nodes.map(n=>n.text).join(''),locked:f.locked||f.nodes.length>1||!!locked},
          value=>{
            const tagXml=xml.slice(f.begin,f.end);
            const dirty=/\sdirty\s*=/.test(tagXml)?tagXml.replace(/\sdirty\s*=\s*["'][^"']*["']/,' dirty="1"'):
              tagXml.replace(/(\/?\>)$/,' dirty="1"$1');
            changes.push([f.begin,f.end,dirty]);
            if(f.nodes.length)f.nodes[0].replace(value);
            else changes.push([insert,insert,'<'+f.prefix+'t>'+escape(value)+'</'+f.prefix+'t>']);
          });
      }
    }
    if(tag==='t' && !isSelfClosing){
      requirePart(!textNode,'nested text');
      textNode={start:pos,text:'',locked:!!locked};
    }
  });
  parser.on('text',s=>{if(textNode)textNode.text+=s;});
  parser.on('cdata',s=>{if(textNode){textNode.text+=s;textNode.locked=true;}});
  parser.on('closetag',()=>{
    const {tag,protect}=stack.pop();
    const cell=cells.at(-1);
    if(tag==='run' && cell && cell.prefix!==undefined)
      cell.insert=xml.lastIndexOf('</',parser.position-1);
    if(tag==='tr')rows.pop();
    if(tag==='tc'){
      cells.pop();
      const row=rows.at(-1);
      requirePart(row && cell,'cell structure');
      if(!cell.complex && cell.runs===1 && !cell.text && row.label && cell.insert!==undefined){
        add({name:row.label,text:'',locked:false},value=>{
          const t=cell.prefix+'t';
          changes.push([cell.insert,cell.insert,'<'+t+'>'+escape(value)+'</'+t+'>']);
        });
      }
      const label=cell.text.trim();
      row.label=!cell.complex && label.length<=40 && /\p{L}/u.test(label)?label:'';
    }
    if(tag==='t' && textNode){
      const end=xml.lastIndexOf('</',parser.position-1);
      const {start,text}=textNode;
      const complex=textNode.locked||xml.slice(start,end).includes('<');
      if(cell){cell.text+=text;cell.complex ||= complex;}
      const replace=value=>changes.push([start,end,escape(value)]);
      if(field){
        field.nodes.push({text,replace});
        field.locked ||= complex;
      }else if(text.trim())add({text,locked:complex},replace);
      textNode=null;
    }
    if(protect)locked--;
  });
  parser.write(xml).close();
  requirePart(!field,'unclosed field');
  return ()=>{
    if(!changes.length)return null;
    const pieces=[];
    let cursor=0;
    for(const [start,end,value] of changes.sort((a,b)=>a[0]-b[0])){
      requirePart(start>=cursor,'overlapping changes');
      pieces.push(xml.slice(cursor,start),value);
      cursor=end;
    }
    pieces.push(xml.slice(cursor));
    return pieces.join('').replace(/<([\w]+:)?linesegarray\b[^>]*>[\s\S]*?<\/(?:[\w]+:)?linesegarray>/g,'');
  };
}

export async function openHwpx(bytes, add) {
  preflightZip(bytes);
  const zip=await JSZip.loadAsync(bytes);
  const names=Object.keys(zip.files);
  requirePart(!names.some(n=>/signature|encrypt/i.test(n)), 'signed or encrypted package');
  const decode=new TextDecoder('utf-8',{fatal:true,ignoreBOM:true});
  const read=async name=>decode.decode(await zip.file(name).async('uint8array'));
  requirePart(zip.file('Contents/header.xml') && zip.file('Contents/content.hpf') &&
    await zip.file('mimetype')?.async('string')==='application/hwp+zip','package');
  const header=await read('Contents/header.xml');
  if(zip.file('META-INF/manifest.xml'))requirePart(!/encryption-data/i.test(await read('META-INF/manifest.xml')),'encrypted document');
  requirePart(!/<(?:[\w]+:)?(?:documentProtection|docProtect)\b/i.test(header),'document protection');
  const xml=await read('Contents/content.hpf');
  const sections=names.filter(n=>/^Contents\/section\d+\.xml$/.test(n)).sort((a,b)=>a.localeCompare(b,'en',{numeric:true}));
  requirePart(sections.length && Number(header.match(/\bsecCnt=["'](\d+)/)?.[1])===sections.length,'sections');
  const patches=[];
  for(const [i,name] of sections.entries()){
    requirePart(name==='Contents/section'+i+'.xml' && xml.includes(name),'section index');
    patches.push([name,scanSection(await read(name),add)]);
  }
  return async ()=>{
    for(const [name,apply] of patches){
      const result=apply();
      if(result!==null)zip.file(name,result);
    }
    for(const name of names)if(/^(Preview\/Prv(Text\.txt|Image\.(png|jpg|bmp))|META-INF\/rhwp.*)$/i.test(name)){
      requirePart(!xml.includes(name),'referenced preview');
      zip.remove(name);
    }
    zip.file('mimetype','application/hwp+zip',{compression:'STORE'});
    return zip.generateAsync({type:'nodebuffer',compression:'DEFLATE'});
  };
}
