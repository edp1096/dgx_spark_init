import test from 'node:test';
import assert from 'node:assert/strict';
import { validateEdits } from './guard.mjs';

const REV = 'rev-1';
const fixture = () => [
  { id: 'intro', text: 'Hello', locked: false },
  { id: 'seal', text: 'Locked', locked: true },
  { id: 'outro', text: '안녕 😀', locked: false },
];

test('applies valid edits without mutating the input', () => {
  const segments = fixture();
  const edits = [
    { id: 'intro', expected: 'Hello', text: 'Hi' },
    { id: 'outro', expected: '안녕 😀', text: '잘 가\t😀\r\n' },
  ];
  const result = validateEdits(segments, edits, REV, REV);
  assert.deepEqual(result, [
    { id: 'intro', text: 'Hi', locked: false },
    { id: 'seal', text: 'Locked', locked: true },
    { id: 'outro', text: '잘 가\t😀\r\n', locked: false },
  ]);
  assert.deepEqual(segments, fixture());
  assert.notEqual(result, segments);
});

test('accepts an empty edit list', () => {
  const segments = fixture();
  const result = validateEdits(segments, [], REV, REV);
  assert.deepEqual(result, fixture());
  assert.notEqual(result, segments);
});

test('requires the exact current revision', () => {
  for (const [revision, expectedRevision] of [
    ['rev-2', REV],
    [REV, 'rev-2'],
    ['', ''],
    [undefined, undefined],
    [null, null],
    [REV, undefined],
    [1, 1],
  ]) {
    assert.throws(
      () => validateEdits(fixture(), [], revision, expectedRevision),
      /revision/i,
    );
  }
});

test('rejects duplicate segment and edit ids', () => {
  assert.throws(
    () =>
      validateEdits(
        [...fixture(), { id: 'intro', text: 'Other', locked: false }],
        [],
        REV,
        REV,
      ),
    /duplicate/i,
  );
  assert.throws(
    () =>
      validateEdits(
        fixture(),
        [
          { id: 'intro', expected: 'Hello', text: 'Hi' },
          { id: 'intro', expected: 'Hello', text: 'Again' },
        ],
        REV,
        REV,
      ),
    /duplicate/i,
  );
});

test('rejects unknown, locked, and stale-text edits atomically', () => {
  const segments = fixture();
  assert.throws(
    () => validateEdits(segments, [{ id: 'missing', expected: 'x', text: 'y' }], REV, REV),
    /unknown/i,
  );
  assert.throws(
    () => validateEdits(segments, [{ id: 'seal', expected: 'Locked', text: 'Open' }], REV, REV),
    /locked/i,
  );
  for (const expected of ['Hell', 'hello', 'Hello ', '']) {
    assert.throws(
      () => validateEdits(segments, [{ id: 'intro', expected, text: 'Hi' }], REV, REV),
      /mismatch/i,
    );
  }
  assert.throws(
    () =>
      validateEdits(
        segments,
        [
          { id: 'intro', expected: 'Hello', text: 'Hi' },
          { id: 'outro', expected: 'wrong', text: 'Bye' },
        ],
        REV,
        REV,
      ),
    /mismatch/i,
  );
  assert.deepEqual(segments, fixture());
});

test('rejects empty replacement text but allows whitespace', () => {
  assert.throws(
    () => validateEdits(fixture(), [{ id: 'intro', expected: 'Hello', text: '' }], REV, REV),
    /empty/i,
  );
  const result = validateEdits(
    fixture(),
    [{ id: 'intro', expected: 'Hello', text: ' ' }],
    REV,
    REV,
  );
  assert.equal(result[0].text, ' ');
});

test('rejects XML 1.0 invalid controls and unpaired surrogates', () => {
  const invalid = [
    '\u0000',
    '\u0001',
    '\u0008',
    '\u000b',
    '\u000c',
    '\u001f',
    '\ufffe',
    '\uffff',
    '\ud800',
    '\udc00',
    '\ud800\ud800',
    '\udc00\ud800',
    'x\u0000y',
  ];
  for (const text of invalid) {
    assert.throws(
      () => validateEdits(fixture(), [{ id: 'intro', expected: 'Hello', text }], REV, REV),
      /XML/i,
    );
  }
});

test('accepts XML 1.0 valid characters and astral text', () => {
  const valid = ['\t', '\n', '\r', '\u0085', '😀', '\ufffd', 'a\tb\nc\rd'];
  for (const text of valid) {
    const result = validateEdits(
      fixture(),
      [{ id: 'intro', expected: 'Hello', text }],
      REV,
      REV,
    );
    assert.equal(result[0].text, text);
  }
});

test('rejects malformed inputs', () => {
  assert.throws(() => validateEdits(null, [], REV, REV), /segments/i);
  assert.throws(() => validateEdits(fixture(), null, REV, REV), /edits/i);
  assert.throws(
    () => validateEdits([{ id: '', text: 'x', locked: false }], [], REV, REV),
    /id/i,
  );
  assert.throws(
    () => validateEdits([{ id: 'a', text: 1, locked: false }], [], REV, REV),
    /text/i,
  );
  assert.throws(
    () => validateEdits([{ id: 'a', text: 'x', locked: 'no' }], [], REV, REV),
    /locked/i,
  );
  assert.throws(() => validateEdits(fixture(), [null], REV, REV), /edit/i);
  assert.throws(
    () => validateEdits(fixture(), [{ id: 'intro', expected: 'Hello', text: 1 }], REV, REV),
    /text/i,
  );
});
