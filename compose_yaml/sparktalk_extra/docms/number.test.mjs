import test from 'node:test';
import assert from 'node:assert/strict';
import {assertSameNumbers} from './numbers.mjs';

test('accepts reordered plain numbers and ignores thousands separators', () => {
  assert.doesNotThrow(() => assertSameNumbers('1,000개와 25개', '25 items and 1000 items'));
  assert.doesNotThrow(() => assertSameNumbers('1,000.00', '1000'));
  assert.doesNotThrow(() => assertSameNumbers('제1회 3명', '1st: 3 people'));
  assert.doesNotThrow(() => assertSameNumbers('-1,000.50', '-1000.5'));
});

test('rejects missing, added, changed and duplicated numbers', () => {
  assert.throws(() => assertSameNumbers('3명, 4개', '3 people'), /missing: number:4/);
  assert.throws(() => assertSameNumbers('3명', '3 people, 4 boxes'), /added: number:4/);
  assert.throws(() => assertSameNumbers('1,000', '2,000'), /number:1000/);
  assert.throws(() => assertSameNumbers('1, 1', '1'), /missing: number:1/);
  assert.throws(() => assertSameNumbers('-1,000', '1,000'), /number:-1000.*number:1000/);
});

test('matches equivalent Korean, English and numeric dates', () => {
  assert.doesNotThrow(() => assertSameNumbers('2025년 3월 12일 회의', 'Meeting on March 12, 2025'));
  assert.doesNotThrow(() => assertSameNumbers('일시2025-03-12', '2025년 3월 12일'));
  assert.doesNotThrow(() => assertSameNumbers('2025. 3. 12.', '12th of March 2025'));
  assert.doesNotThrow(() => assertSameNumbers('2025-03-12', '03/12/2025'));
  assert.doesNotThrow(() => assertSameNumbers('2025년 3월', 'March 2025'));
});

test('rejects changed, missing or added dates', () => {
  assert.throws(() => assertSameNumbers('2025-03-12', '2025-12-03'), /missing: date:2025-03-12.*added: date:2025-12-03/);
  assert.throws(() => assertSameNumbers('2025-03-12', '2025-03-12 (2025-04-12)'), /added: date:2025-04-12/);
  assert.throws(() => assertSameNumbers('2025년 3월 12일', 'March 21, 2025'), /missing: date:2025-03-12/);
});

test('matches amounts across Korean and English currency forms', () => {
  assert.doesNotThrow(() => assertSameNumbers('총액1,000원', 'Total: KRW 1,000'));
  assert.doesNotThrow(() => assertSameNumbers('1,000원', '1,000 won'));
  assert.doesNotThrow(() => assertSameNumbers('1,000원', '₩1,000'));
  assert.doesNotThrow(() => assertSameNumbers('1,000달러', '$1,000'));
  assert.doesNotThrow(() => assertSameNumbers('$1,000', 'USD 1,000'));
  assert.doesNotThrow(() => assertSameNumbers('2,500.00유로', 'EUR 2,500'));
});

test('rejects changed, missing or added amounts and currencies', () => {
  assert.throws(() => assertSameNumbers('1,000원', '2,000원'), /money:KRW:1000/);
  assert.throws(() => assertSameNumbers('1,000원', '1,000달러'), /money:KRW:1000.*money:USD:1000/);
  assert.throws(() => assertSameNumbers('1,000원', '1,000'), /missing: money:KRW:1000.*added: number:1000/);
  assert.throws(() => assertSameNumbers('$1,000', 'USD 1,000 and $5'), /added: money:USD:5/);
});

test('matches equivalent percentage forms and rejects changes', () => {
  assert.doesNotThrow(() => assertSameNumbers('12.5%', '12.5 percent'));
  assert.doesNotThrow(() => assertSameNumbers('최대50%', 'up to 50퍼센트'));
  assert.doesNotThrow(() => assertSameNumbers('50%', '50 per cent'));
  assert.throws(() => assertSameNumbers('50%', '50'), /missing: percent:50.*added: number:50/);
  assert.throws(() => assertSameNumbers('50%', '60%'), /percent:50.*percent:60/);
  assert.throws(() => assertSameNumbers('50%', '50% and 10%'), /added: percent:10/);
});
