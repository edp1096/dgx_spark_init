import test, { after, before } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import JSZip from 'jszip';
import { renderLongHancomText } from './hancom-text.mjs';
import { renderHancom } from './hancom.mjs';
import { validateHwpx } from './hwpx-validation.mjs';

const SECTION = 'Contents/section0.xml';
const HEADER = 'Contents/header.xml';
const MIMETYPE = 'application/hwp+zip';

let workDir;
let validBytes;

before(async () => {
  workDir = await fs.mkdtemp(path.join(os.tmpdir(), 'hwpx-validation-'));
  const rendered = await renderHancom(
    {
      format: 'hwpx',
      title: 'Validation fixture',
      sections: [
        {
          heading: 'Summary',
          paragraphs: ['A real table follows.'],
          table: [
            ['Name', 'Value'],
            ['Alpha', 'Beta'],
          ],
        },
      ],
    },
    workDir,
  );
  validBytes = new Uint8Array(Buffer.from(rendered.file.data, 'base64'));
});

after(async () => {
  if (workDir) await fs.rm(workDir, { recursive: true, force: true });
});

// The first local ZIP header must be a stored "mimetype" entry.
function assertStoredMimetypeFirst(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  assert.equal(view.getUint32(0, true), 0x04034b50, 'expected ZIP local header');
  assert.equal(view.getUint16(8, true), 0, 'mimetype must use STORE');
  const nameLength = view.getUint16(26, true);
  assert.equal(
    Buffer.from(bytes.subarray(30, 30 + nameLength)).toString('utf8'),
    'mimetype',
    'mimetype must be the first ZIP entry',
  );
}

async function rewriteHwpx(bytes, mutate) {
  const source = await JSZip.loadAsync(bytes);
  await mutate(source);

  const mimetype = await source.file('mimetype')?.async('string');
  assert.equal(mimetype?.trim(), MIMETYPE, 'generated fixture must have HWPX mimetype');

  // Rebuild with mimetype explicitly first and STORE-compressed.
  const output = new JSZip();
  output.file('mimetype', mimetype, { compression: 'STORE' });
  for (const name of Object.keys(source.files)) {
    if (name === 'mimetype') continue;
    const entry = source.file(name);
    if (!entry) continue;
    if (entry.dir) output.folder(name);
    else output.file(name, await entry.async('uint8array'), { compression: 'DEFLATE' });
  }

  const result = await output.generateAsync({
    type: 'uint8array',
    compression: 'DEFLATE',
  });
  assertStoredMimetypeFirst(result);
  return result;
}

async function editXml(zip, name, transform) {
  const entry = zip.file(name);
  assert.ok(entry, `missing ${name}`);
  const xml = await entry.async('string');
  const next = transform(xml);
  assert.notEqual(next, xml, `mutation did not change ${name}`);
  zip.file(name, next, { compression: 'DEFLATE' });
}

test('accepts the unmodified HWPX fixture', async () => {
  assertStoredMimetypeFirst(validBytes);
  await validateHwpx(validBytes);
});

for (const [label, part, pattern, replacement, reason] of [
  ['coordinates', SECTION, /rowAddr="0"/, 'rowAddr="1"', /position/],
  ['overlap', SECTION, /colSpan="1"/, 'colSpan="2"', /overlapping/],
  ['overflow', SECTION, /rowSpan="1"/, 'rowSpan="3"', /span/],
  ['hole', SECTION, /colCnt="2"/, 'colCnt="3"', /incomplete/],
  ['huge grid', SECTION, /rowCnt="2"/, 'rowCnt="999999999"', /dimensions/],
  ['style', SECTION, /charPrIDRef="\d+"/, 'charPrIDRef="99999"', /charPrIDRef/],
  ['image', SECTION, /<hp:p /, '<hp:p binaryItemIDRef="missing" ', /image reference/],
  ['section count', HEADER, /secCnt="1"/, 'secCnt="2"', /section count/],
  ['manifest', 'Contents/content.hpf', /section0.xml/, 'missing.xml', /manifest/],
  ['broken XML', SECTION, /<hp:p /, '<bad><hp:p ', /unexpected close tag/],
]) {
  test('rejects ' + label, async () => {
    const data = await rewriteHwpx(validBytes, zip =>
      editXml(zip, part, xml => xml.replace(pattern, replacement)));
    await assert.rejects(validateHwpx(data), reason);
  });
}

test('bulk HWPX preserves stored mimetype and all 120 paragraphs', async () => {
  const paragraphs = Array.from({length:120}, (_,i) => '한글 ' + i + ' <끝> & $&');
  const result = await renderLongHancomText({format:'hwpx', sections:[{paragraphs}]}, workDir);
  const bytes = Buffer.from(result.files[0].data, 'base64');
  assertStoredMimetypeFirst(bytes);
  const zip = await JSZip.loadAsync(bytes);
  const xml = await zip.file(SECTION).async('string');
  for (const [i] of paragraphs.entries()) assert.ok(xml.includes('한글 ' + i + ' &lt;끝&gt; &amp; $&amp;'));
  zip.file('mimetype', MIMETYPE, {compression:'DEFLATE'});
  await assert.rejects(validateHwpx(await zip.generateAsync({type:'uint8array'})), /mimetype/);
});

test('merged cell spanning two columns covers both grid slots', async () => {
  const bytes = await rewriteHwpx(validBytes, zip =>
    editXml(zip, SECTION, xml => xml.replace(/<hp:tr>.*?<\/hp:tr>/s, row =>
      row.replace('colSpan="1"', 'colSpan="2"').replace(/(<\/hp:tc>)\s*<hp:tc\b.*?<\/hp:tc>/s, '$1'))));
  await validateHwpx(bytes);
});
