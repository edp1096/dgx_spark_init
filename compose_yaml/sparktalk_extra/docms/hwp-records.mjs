// Edit HWP5 text records in place within a copy of the original compound file.
// All offsets, including character-shape boundaries, count UTF-16 code units.
import CFB from 'cfb';
import {inflateRawSync, deflateRawSync} from 'node:zlib';
import {HwpDocument} from '@rhwp/core';

function requireHwp(ok, detail) {
  if (!ok) throw Error('Unsupported HWP: '+detail);
}

function records(data) {
  const out=[];
  for(let p=0;p<data.length;) {
    const word=data.readUInt32LE(p); p+=4;
    let size=word>>>20;
    if(size===4095){size=data.readUInt32LE(p); p+=4;}
    requireHwp(p+size<=data.length && out.length<500000,'record length');
    out.push({tag:word&1023,level:word>>>10&1023,data:data.subarray(p,p+size)});
    p+=size;
  }
  return out;
}

function pack({tag,level,data}) {
  const head=Buffer.alloc(data.length>=4095?8:4);
  head.writeUInt32LE((tag | level<<10 | Math.min(data.length,4095)<<20)>>>0);
  if(head.length===8)head.writeUInt32LE(data.length,4);
  return Buffer.concat([head,data]);
}

function paragraph(header, children, fields, add, label) {
  const text=children.find(x=>x.tag===67);
  if(!text){
    if(label && (header.data.readUInt32LE(0)&0x7fffffff)===1 && children.some(c=>c.tag===68)){
      let replacement;
      add({name:label,text:'',locked:false},value=>{replacement=value;});
      return ()=>{
        if(!replacement)return;
        header.insert={tag:67,level:header.level+1,data:Buffer.from(replacement+'\r','utf16le')};
        header.data.writeUInt32LE(((header.data.readUInt32LE(0)&0x80000000)|replacement.length+1)>>>0,0);
        header.data.writeUInt16LE(0,16);
        for(const child of children)if(child.tag===69)child.omit=true;
      };
    }
    return;
  }
  const shape=children.find(x=>x.tag===68);
  requireHwp(shape && shape.data.length%8===0 && text.data.length%2===0,'paragraph structure');
  const source=text.data.toString('utf16le');
  const boundaries=new Set();
  for(let i=0;i<shape.data.length;i+=8)boundaries.add(shape.data.readUInt32LE(i));
  const controls=children.filter(x=>x.tag===71 && x.data.toString('ascii',0,4)==='klc%');
  const patches=[];
  let active=null;
  for(let i=0;i<source.length;){
    const code=source.charCodeAt(i);
    if(code<32){
      const width=(code>=1&&code<=9||code===11||code===12||code>=14&&code<=23)?8:1;
      requireHwp(i+width<=source.length,'control length');
      if(code===3){
        requireHwp(!active,'nested field');
        const click=text.data.toString('ascii',2*i+2,2*i+6)==='klc%';
        const ctrl=click?controls.shift():null;
        let field;
        if(ctrl){
          const id=ctrl.data.readUInt32LE(11+ctrl.data.readUInt16LE(9)*2);
          field=fields.get(id);
        }
        active={start:i+8,ctrl,field};
      }else if(code===4){
        requireHwp(active,'orphan field end');
        const {start,ctrl,field}=active;
        if(field?.name){
          const end=i, value=source.slice(start,end);
          const locked=!field.editableInForm || /[\x00-\x1f]/.test(value) ||
            [...boundaries].some(b=>b>start&&b<i);
          add({text:value,name:field.name,locked}, v=>patches.push({start,end,v,ctrl}));
        }
        active=null;
      }
      i+=width;
      continue;
    }
    const start=i++;
    while(i<source.length && source.charCodeAt(i)>=32 && !boundaries.has(i))i++;
    const end=i, value=source.slice(start,end);
    if(!active && value.trim()) {
      const end=i;
      add({text:value,locked:children.some(x=>x.tag===70)}, v=>patches.push({start,end,v}));
    }
  }
  requireHwp(!active,'field crosses paragraphs');
  return ()=>{
    if(!patches.length)return;
    let result=source;
    for(const {start,end,v,ctrl} of patches.sort((a,b)=>b.start-a.start)){
      result=result.slice(0,start)+v+result.slice(end);
      if(ctrl)ctrl.data.writeUInt32LE((ctrl.data.readUInt32LE(4)|0x8000)>>>0,4);
      const delta=v.length-(end-start);
      for(let i=0;i<shape.data.length;i+=8){
        const pos=shape.data.readUInt32LE(i);
        if(pos>=end && pos>start)shape.data.writeUInt32LE(pos+delta,i);
      }
    }
    text.data=Buffer.from(result,'utf16le');
    const flags=header.data.readUInt32LE(0)&0x80000000;
    header.data.writeUInt32LE((flags|result.length)>>>0,0);
    // Invalidate line layout only for changed paragraphs.
    header.data.writeUInt16LE(0,16);
    for(const child of children)if(child.tag===69)child.omit=true;
  };
}

export function openHwp(bytes,add) {
  requireHwp(bytes.subarray(0,8).toString('hex')==='d0cf11e0a1b11ae1','signature');
  const c=CFB.read(bytes,{type:'buffer'});
  const head=CFB.find(c,'/FileHeader')?.content;
  requireHwp(head?.toString('ascii',0,17)==='HWP Document File' && head[35]===5,'version');
  const flags=head.readUInt32LE(36);
  requireHwp(!(flags & ~1),'protected, signed or extended file');
  const streams=c.FullPaths.flatMap((path,i)=>/\/BodyText\/Section\d+$/.test(path)?[c.FileIndex[i]]:[])
    .sort((a,b)=>Number(a.name.slice(7))-Number(b.name.slice(7)));
  requireHwp(streams.length>0 && streams.length<=1024,'sections');
  let budget=128<<20;
  const sections=streams.map((stream,i)=>{
    requireHwp(stream.name==='Section'+i && budget>0,'section order or size');
    const data=flags&1?inflateRawSync(stream.content,{maxOutputLength:budget}):Buffer.from(stream.content);
    budget-=data.length;
    requireHwp(budget>=0,'size');
    return {stream,rows:records(data)};
  });
  const doc=new HwpDocument(bytes);
  const fields=new Map();
  try {
    for(const f of JSON.parse(doc.getFieldList())){
      if(f.fieldType!=='clickhere')continue;
      requireHwp(!fields.has(f.fieldId),'duplicate field ID');
      fields.set(f.fieldId,f);
    }
  }finally{doc.free();}
  for(const section of sections){
    const {rows}=section;
    section.apply=[];
    let lastCell;
    const protectedLists=[];
    const tableLevels=new Set();
    for(let i=0;i<rows.length;i++){
      const record=rows[i];
      while(protectedLists.length && (record.level<protectedLists.at(-1) ||
          record.level===protectedLists.at(-1) && record.tag!==66)) protectedLists.pop();
      for(const level of tableLevels)if(level>record.level)tableLevels.delete(level);
      if(record.tag===77)tableLevels.add(record.level);
      if(record.tag===72 && tableLevels.has(record.level) && record.data.length>=38 &&
          (record.data.readUInt16LE(6)&2))protectedLists.push(record.level);
      if(record.tag!==66)continue;
      let j=i+1;
      const children=[];
      while(j<rows.length && rows[j].level>rows[i].level){
        if(rows[j].level===rows[i].level+1)children.push(rows[j]);
        j++;
      }
      // A single-paragraph cell immediately to the right of a label.
      const list=rows[i-1];
      const cell=tableLevels.has(rows[i].level) && list?.tag===72 && list.level===rows[i].level && list.data.length>=38 &&
        list.data.readUInt32LE(0)===1 && list.data.readUInt16LE(12)===1 && list.data.readUInt16LE(14)===1;
      let label;
      if(cell){
        const x=list.data.readUInt16LE(8),y=list.data.readUInt16LE(10);
        if(lastCell?.next===i-1 && lastCell.x+1===x && lastCell.y===y)label=lastCell.label;
        const raw=children.find(c=>c.tag===67)?.data.toString('utf16le').trim()||'';
        lastCell={x,y,next:j,label:raw.length<=40 && !/[\x00-\x1f]/.test(raw) && /\p{L}/u.test(raw)?raw:''};
      }else lastCell=null;
      const save=protectedLists.length?(s,set)=>add({...s,locked:true},set):add;
      const fn=paragraph(rows[i],children,fields,save,label);
      if(fn)section.apply.push(fn);
    }
  }
  return ()=>{
    for(const {stream,rows,apply} of sections){
      for(const fn of apply)fn();
      const data=Buffer.concat(rows.filter(r=>!r.omit).flatMap(r=>r.insert?[pack(r),pack(r.insert)]:[pack(r)]));
      stream.content=flags&1?deflateRawSync(data):data;
      stream.size=stream.content.length;
    }
    for(const name of ['/PrvText','/PrvImage'])CFB.utils.cfb_del(c,name);
    CFB.utils.cfb_gc(c);
    return CFB.write(c,{type:'buffer'});
  };
}
