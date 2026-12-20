// Checks for DocMS-generated packages only. Table and reference invariants
// adapted from hwpxin lint.py (MIT, see THIRD_PARTY_NOTICES.md).
import JSZip from 'jszip';
import { SaxesParser } from 'saxes';

function check(ok, message) {
  if (!ok) throw Error('Invalid HWPX: ' + message);
}

function number(value, field) {
  check(/^\d+$/.test(value) && Number.isSafeInteger(Number(value)), field);
  return Number(value);
}

async function parse(zip, path, open, close) {
  const file = zip.file(path);
  check(file, 'missing ' + path);
  const parser = new SaxesParser();
  parser.on('doctype', () => check(false, 'unexpected DTD'));
  parser.on('opentag', ({name, attributes}) => open(name.split(':').pop(), attributes));
  if (close) parser.on('closetag', ({name}) => close(name.split(':').pop()));
  parser.write(await file.async('string')).close();
}

// Bound the grid before allocating it, then stop at the first collision.
// Even a broken span can visit at most the declared grid plus one cell.
function finishCell(t) {
  const {row, col, height, width} = t.cell;
  check(row === t.row && col >= 0 && width > 0 && height > 0 &&
    row + height <= t.rows && col + width <= t.cols, 'invalid cell position or span');
  for (let y = row; y < row + height; y++) {
    for (let x = col; x < col + width; x++) {
      const index = y * t.cols + x;
      check(!t.grid[index], 'overlapping cells at ' + y + ',' + x);
      t.grid[index] = 1;
    }
  }
  t.cell = null;
}

async function checkSection(zip, path, styles, items) {
  const tables = [];
  let properties = 0;
  await parse(zip, path, (tag, a) => {
    for (const [ref, ids] of styles) {
      if (a[ref] !== undefined) check(ids.has(a[ref]), 'unknown ' + ref + ' in ' + path);
    }
    if (a.binaryItemIDRef !== undefined) check(items.has(a.binaryItemIDRef), 'missing image reference');
    if (tag === 'secPr') properties++;
    if (tag === 'tbl') {
      const rows = number(a.rowCnt, 'rowCnt'), cols = number(a.colCnt, 'colCnt');
      check(rows && cols && rows * cols <= 1000000, 'table dimensions');
      tables.push({rows, cols, grid: new Uint8Array(rows * cols), row: -1});
    }
    const t = tables.at(-1);
    if (tag === 'tr') {
      check(t && !t.inRow, 'unexpected row');
      t.inRow = true;
      t.row++;
    } else if (tag === 'tc') {
      check(t?.inRow && !t.cell, 'unexpected cell');
      t.cell = {};
    } else if (tag === 'cellAddr') {
      check(t?.cell && t.cell.row === undefined, 'unexpected cell address');
      t.cell.row = number(a.rowAddr, 'rowAddr');
      t.cell.col = number(a.colAddr, 'colAddr');
    } else if (tag === 'cellSpan') {
      check(t?.cell && t.cell.width === undefined, 'unexpected cell span');
      t.cell.height = number(a.rowSpan, 'rowSpan');
      t.cell.width = number(a.colSpan, 'colSpan');
    }
  }, tag => {
    const t = tables.at(-1);
    if (tag === 'tc') finishCell(t);
    if (tag === 'tr') t.inRow = false;
    if (tag === 'tbl') {
      check(t.row + 1 === t.rows && !t.grid.includes(0), 'incomplete table grid');
      tables.pop();
    }
  });
  check(properties === 1, 'section properties in ' + path);
}

export async function validateHwpx(bytes) {
  const raw = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  check(raw.length >= 38 && raw.readUInt32LE(0) === 0x04034b50 &&
    raw.readUInt16LE(8) === 0 && raw.readUInt16LE(26) === 8 &&
    raw.toString('ascii', 30, 38) === 'mimetype', 'mimetype must be first and stored');
  const zip = await JSZip.loadAsync(bytes);
  check(await zip.file('mimetype')?.async('string') === 'application/hwp+zip', 'mimetype value');
  const items = new Map(), spine = [];
  await parse(zip, 'Contents/content.hpf', (tag, a) => {
    if (tag === 'item') {
      check(a.id && !items.has(a.id) && a.href && zip.file(a.href), 'manifest item');
      items.set(a.id, a.href);
    }
    if (tag === 'itemref') spine.push(a.idref);
  });
  check(spine.every(id => items.has(id)), 'missing spine reference');
  const styles = new Map(['charPr','paraPr','style','borderFill'].map(k => [k+'IDRef', new Set()]));
  let count;
  await parse(zip, 'Contents/header.xml', (tag, a) => {
    if (tag === 'head') count = number(a.secCnt, 'secCnt');
    if (a.id !== undefined) styles.get(tag+'IDRef')?.add(a.id);
  });
  const sections = zip.file(/^Contents\/section\d+\.xml$/);
  check(count && count === sections.length, 'section count');
  const listed = new Set(items.values());
  for (let i = 0; i < count; i++) {
    const path = 'Contents/section' + i + '.xml';
    check(listed.has(path), 'missing section ' + i);
    await checkSection(zip, path, styles, items);
  }
}

export async function exportHwpx(zip) {
  zip.file('mimetype', await zip.file('mimetype').async('string'), {compression:'STORE'});
  const bytes = await zip.generateAsync({type:'uint8array', compression:'DEFLATE'});
  check(bytes.length <= 24 * 1024 * 1024, 'size limit');
  await validateHwpx(bytes);
  return bytes;
}
