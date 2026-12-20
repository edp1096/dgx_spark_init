// Central-directory preflight for untrusted ZIP/HWPX buffers before JSZip.
// Classic ZIP only: STORE/DEFLATE, no encryption, multi-disk or ZIP64.
const MAX_FILES = 4096;
const MAX_TOTAL = 128 * 1024 * 1024;
const MAX_NAME = 1024;
const REJECT_FLAGS = 0x0001 | 0x0020 | 0x0040 | 0x2000;
const RESERVED = /^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\.|$)/i;
const utf8 = new TextDecoder('utf-8', {fatal: true, ignoreBOM: true});
const fail = reason => { throw Error('Invalid ZIP: ' + reason); };

/**
 * Check an untrusted ZIP buffer before passing it to JSZip. Throws on
 * malformed or unsafe archives; returns true when it passes.
 */
export function preflightZip(buf) {
  const bytes = buf instanceof Uint8Array ? buf :
    ArrayBuffer.isView(buf) ? new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength) :
    buf instanceof ArrayBuffer ? new Uint8Array(buf) : fail('expected a byte buffer');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const u16 = off => view.getUint16(off, true);
  const u32 = off => view.getUint32(off, true);
  const len = bytes.length;
  if (len < 22) fail('too short');

  // End of central directory; its comment length must consume the tail exactly.
  let eocd = -1;
  for (let i = len - 22, min = Math.max(0, len - 22 - 0xffff); i >= min; i--) {
    if (u32(i) === 0x06054b50 && i + 22 + u16(i + 20) === len) { eocd = i; break; }
  }
  if (eocd < 0) fail('end of central directory not found');
  if (u16(eocd + 4) || u16(eocd + 6) || u16(eocd + 8) !== u16(eocd + 10)) fail('multi-disk archive');
  const count = u16(eocd + 10), cdSize = u32(eocd + 12), cdOffset = u32(eocd + 16);
  if (count === 0xffff || cdSize === 0xffffffff || cdOffset === 0xffffffff) fail('ZIP64 unsupported');
  if (!count) fail('empty archive');
  if (count > MAX_FILES) fail(`more than ${MAX_FILES} entries`);
  if (cdOffset > eocd || cdSize > eocd - cdOffset) fail('central directory out of bounds');
  const cdEnd = cdOffset + cdSize;

  const seen = new Set(), files = new Set(), ranges = [];
  let p = cdOffset, total = 0;
  for (let n = 0; n < count; n++) {
    if (p + 46 > cdEnd || u32(p) !== 0x02014b50) fail('bad central directory entry');
    const host = u16(p + 4) >>> 8, flags = u16(p + 8), method = u16(p + 10);
    const compSize = u32(p + 20), uncompSize = u32(p + 24), nameLen = u16(p + 28);
    const next = p + 46 + nameLen + u16(p + 30) + u16(p + 32);
    if (next > cdEnd) fail('truncated central directory entry');
    if (u16(p + 34)) fail('multi-disk entry');
    if (flags & REJECT_FLAGS) fail('encrypted or patched entry');
    if (method !== 0 && method !== 8) fail('unsupported compression method');
    if (compSize === 0xffffffff || uncompSize === 0xffffffff || u32(p + 42) === 0xffffffff) fail('ZIP64 unsupported');
    if (!nameLen || nameLen > MAX_NAME) fail('bad entry path length');
    if (method === 0 ? compSize !== uncompSize : compSize < 2) fail('bad compressed size');
    const type = (u32(p + 38) >>> 16) & 0o170000;
    if (host === 3 && type && type !== 0o100000 && type !== 0o040000) fail('special file entry');
    total += uncompSize;
    if (total > MAX_TOTAL) fail('uncompressed size exceeds 128 MiB');

    const nameOff = p + 46, raw = bytes.subarray(nameOff, nameOff + nameLen);
    let name = '';
    if (flags & 0x800) {
      try { name = utf8.decode(raw); } catch { fail('bad UTF-8 entry path'); }
    } else {
      for (const b of raw) {
        if (b >= 0x80) fail('non-ASCII path without UTF-8 flag');
        name += String.fromCharCode(b);
      }
    }
    if (/[\x00-\x1f\x7f\\:]/.test(name) || name.startsWith('/')) fail('unsafe entry path');
    const dir = name.endsWith('/'), body = dir ? name.slice(0, -1) : name;
    if (!body || body.split('/').some(s => !s || s === '.' || s === '..' ||
      /[. ]$/.test(s) || RESERVED.test(s))) fail('unsafe entry path');
    if (dir && uncompSize) fail('non-empty directory entry');
    const key = body.normalize('NFC').toLowerCase();
    if (seen.has(key)) fail('duplicate entry path');
    seen.add(key);
    if (!dir) files.add(key);

    const local = u32(p + 42);
    if (local + 30 > cdOffset || u32(local) !== 0x04034b50) fail('bad local header');
    if (u16(local + 6) !== flags || u16(local + 8) !== method) fail('local header mismatch');
    const lName = u16(local + 26), start = local + 30 + lName + u16(local + 28);
    if (lName !== nameLen || start > cdOffset) fail('local header does not match central directory');
    for (let j = 0; j < nameLen; j++) if (bytes[local + 30 + j] !== bytes[nameOff + j]) fail('local entry name mismatch');
    if (!(flags & 8) && (u32(local + 14) !== u32(p + 16) || u32(local + 18) !== compSize || u32(local + 22) !== uncompSize)) fail('local size or CRC mismatch');
    const end = start + compSize;
    if (end > cdOffset) fail('compressed data out of bounds');
    ranges.push([local, end]);
    p = next;
  }
  if (p !== cdEnd) fail('central directory size mismatch');
  ranges.sort((a, b) => a[0] - b[0]);
  for (let i = 1; i < ranges.length; i++) if (ranges[i][0] < ranges[i - 1][1]) fail('overlapping entries');
  for (const key of seen) for (let i = key.indexOf('/'); i >= 0; i = key.indexOf('/', i + 1)) {
    if (files.has(key.slice(0, i))) fail('file/directory path conflict');
  }
  return true;
}
