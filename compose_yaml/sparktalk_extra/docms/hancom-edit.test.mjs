import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {renderHancom} from './hancom.mjs';
import {editHancom} from './hancom-edit.mjs';

const source = {
  title: 'Quarterly Report 2026',
  sections: [
    {
      heading: 'Summary',
      paragraphs: [
        'Revenue grew 12% to 345 million across 3 regions.',
        'There are 14 offices and 42 teams.',
      ],
    },
    {
      heading: 'Details',
      paragraphs: ['Contact 7 reviewers before 2027.'],
    },
  ],
};

const replacements = [
  ['Quarterly', 'Annual'],
  ['Report', 'Review'],
  ['Summary', 'Overview'],
  ['Details', 'Notes'],
  ['Revenue', 'Income'],
  ['grew', 'rose'],
  ['million', 'm'],
  ['across', 'in'],
  ['regions', 'areas'],
  ['There', 'Here'],
  ['are', 'were'],
  ['offices', 'branches'],
  ['and', 'with'],
  ['teams', 'groups'],
  ['Contact', 'Call'],
  ['reviewers', 'auditors'],
  ['before', 'in'],
];

function translate(text) {
  let result = text;
  for (const [from, to] of replacements) result = result.replaceAll(from, to);
  assert.notEqual(result, text, `no translation rule matched ${JSON.stringify(text)}`);
  return result;
}

function numbers(segments) {
  return segments.flatMap(({text}) => text.match(/\d+(?:[.,]\d+)*/g) ?? []);
}

for (const format of ['hwp', 'hwpx']) {
  test(`editHancom ${format}: roundtrip, stale revision, and numbers`, async t => {
    const dir = await mkdtemp(join(tmpdir(), 'hancom-edit-'));
    t.after(() => rm(dir, {recursive: true, force: true}));

    const original = await renderHancom({format, ...source}, dir);
    assert.ok(original.file.data.length > 0);

    const inspected = await editHancom({action: 'inspect', format, data: original.file.data});
    assert.equal(typeof inspected.revision, 'string');
    assert.ok(inspected.revision.length > 0);
    assert.ok(Array.isArray(inspected.segments) && inspected.segments.length > 0);
    for (const segment of inspected.segments) {
      assert.equal(typeof segment.id, 'string');
      assert.equal(typeof segment.text, 'string');
    }

    const edits = inspected.segments.map(({id, text}) => ({
      id,
      expected: text,
      text: translate(text),
    }));
    const translated = await editHancom({
      action: 'translate',
      format,
      data: original.file.data,
      revision: inspected.revision,
      edits,
    });
    assert.ok(Array.isArray(translated.files) && translated.files.length > 0);
    const editedData = translated.files[0].data;
    assert.ok(typeof editedData === 'string' && editedData.length > 0);

    const roundtrip = await editHancom({action: 'inspect', format, data: editedData});
    assert.notEqual(roundtrip.revision, inspected.revision);
    assert.deepEqual(roundtrip.segments.map(({id}) => id), inspected.segments.map(({id}) => id));
    assert.deepEqual(roundtrip.segments.map(({text}) => text), edits.map(({text}) => text));
    assert.deepEqual(numbers(roundtrip.segments), numbers(inspected.segments));
    assert.deepEqual(numbers(roundtrip.segments), ['2026', '12', '345', '3', '14', '42', '7', '2027']);

    let stale;
    try {
      stale = await editHancom({
        action: 'translate',
        format,
        data: editedData,
        revision: inspected.revision,
        edits: roundtrip.segments.map(({id, text}) => ({id, expected: text, text})),
      });
    } catch (error) {
      stale = error;
    }
    assert.ok(
      stale instanceof Error || stale?.ok === false || Boolean(stale?.error),
      'stale revision must be rejected',
    );
    if (stale instanceof Error) assert.match(stale.message, /stale|revision|changed|outdated/i);
  });
}

import {HwpDocument} from '@rhwp/core';
import {assertSameNumbers} from './numbers.mjs';
import JSZip from 'jszip';
for(const format of ['hwp','hwpx']){
  test(format+' preserves table, fills a named field, and blocks partial writes', async t=>{
    const dir=await mkdtemp(join(tmpdir(),'form-'));
    t.after(()=>rm(dir,{recursive:true,force:true}));
    const base=await renderHancom({format,sections:[{paragraphs:['Application'],table:[['Name','Price'],['Company','12,300']]}]},dir);
    const doc=new HwpDocument(Buffer.from(base.file.data,'base64'));
    const exportData=()=>Buffer.from(format==='hwp'?doc.exportHwp():doc.exportHwpx()).toString('base64');
    try{
      doc.insertClickHereField(0,0,0,'Enter name','Applicant','applicant',true);
      const data=exportData();
      const request={action:'inspect',data,format};
      const {revision,segments}=await editHancom(request);
      const field=segments.find(s=>s.name==='applicant');
      assert.ok(field && !field.locked);
      const edit={id:field.id,expected:field.text,text:'홍길동 & 김씨'};
      const apply={...request,action:'fill',revision,edits:[edit]};
      const result=await editHancom(apply);
      const saved=await editHancom({...request,data:result.files[0].data});
      assert.equal(saved.segments.find(s=>s.name==='applicant').text,edit.text);
      assert.ok(saved.segments.some(s=>s.text==='12,300'));
      await assert.rejects(editHancom({...apply,edits:[edit,edit]}),/Duplicate/);
      await assert.rejects(editHancom({...apply,edits:[edit,{...edit,id:'absent'}]}),/Unknown/);
      await assert.rejects(editHancom({...apply,edits:[{...edit,expected:'wrong'}]}),/mismatch/);
      const updates=segments.filter(s=>!s.name).map(s=>({id:s.id,expected:s.text,text:s.text==='12,300'?'12,301':s.text}));
      await assert.rejects(editHancom({...apply,action:'translate',edits:updates}),/number/i);
      await assert.rejects(editHancom({...apply,action:'translate',edits:updates.slice(1)}),/Missing/);
      doc.insertClickHereField(0,0,6,'Other','Other','applicant',true);
      const repeated=await editHancom({...request,data:exportData()});
      assert.equal(repeated.segments.filter(s=>s.name==='applicant'&&s.locked).length,2);
    }finally{doc.free();}
  });
}
test('dates and repeated numeric values cannot be rearranged or dropped',()=>{
  assertSameNumbers('2025-03-12, 1,234.5원','2025년 3월 12일 1234.5 KRW');
  for(const [a,b] of [['2025-03-12','2025-12-03'],['12%','12'],['1 2 2','1 2'],['-100','100']])
    assert.throws(()=>assertSameNumbers(a,b));
});

for (const format of ['hwp','hwpx'])test(format+' fills only adjacent blank cells', async t=>{
  const dir=await mkdtemp(join(tmpdir(),'blank-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const original=await renderHancom({format,sections:[{paragraphs:['안내문'],table:[['성명',''],['부서','']]}]},dir);
  const data=original.file.data;
  const {revision,segments}=await editHancom({action:'inspect',format,data});
  const fields=segments.filter(s=>s.name);
  assert.deepEqual(fields.map(f=>f.name),['성명','부서']);
  const edits=fields.map((f,i)=>({id:f.id,expected:'',text:['홍길동','연구소'][i]}));
  const result=await editHancom({format,data,action:'fill',revision,edits});
  assert.ok(result.text.includes('홍길동')&&result.text.includes('연구소'));
  const check=await editHancom({format,data,action:'inspect'});
  assert.deepEqual(check.segments,segments);
});

test('protected HWPX text stays locked and non-edited package data survives', async t=>{
  const dir=await mkdtemp(join(tmpdir(),'protected-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const original=await renderHancom({format:'hwpx',sections:[{paragraphs:['Title'],table:[['Locked','change']]}]},dir);
  const zip=await JSZip.loadAsync(Buffer.from(original.file.data,'base64'));
  const section='Contents/section0.xml';
  const xml=await zip.file(section).async('string');
  zip.file(section,xml.replace(/(<hp:tc\b[^>]*?)protect="0"/, '$1protect="1"'));
  zip.file('BinData/unknown.bin',Buffer.from([1,2,3]));
  const data=await zip.generateAsync({type:'base64'});
  const req={format:'hwpx',action:'inspect',data};
  const {revision,segments}=await editHancom(req);
  const edit=s=>editHancom({...req,action:'edit',revision,edits:[{id:s.id,expected:s.text,text:'수정😀'}]});
  await assert.rejects(edit(segments.find(s=>s.text==='Locked')),/locked/);
  const result=await edit(segments.find(s=>s.text==='change'));
  const out=await JSZip.loadAsync(Buffer.from(result.files[0].data,'base64'));
  for(const name of ['BinData/unknown.bin','Contents/header.xml','Contents/content.hpf'])
    assert.deepEqual(await out.file(name).async('nodebuffer'),await zip.file(name).async('nodebuffer'));
  zip.file('../invalid.xml','bad');
  await assert.rejects(editHancom({...req,data:await zip.generateAsync({type:'base64'})}),/unsafe entry/);
});
