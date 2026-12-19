import assert from 'node:assert/strict';
import test from 'node:test';
import { createYtdlpCheck, failedYtdlp403, requestYtdlp } from './media-runtime.js';

const failed = {
  name: 'media_import', arguments: '{"url":"https://example.org/video"}',
  error: 'SparkTalk Extra Media HTTP 422: {"error":"yt-dlp: ERROR: unable to download video data: HTTP Error 403: Forbidden"}',
};
const reply = { role: 'assistant', tool_trace: [failed, { ...failed, error: 'same media import already failed in this turn; not retried: ' + failed.error }] };

test('only unresolved yt-dlp HTTP 403 failures trigger a check', () => {
  assert.equal(failedYtdlp403(reply.tool_trace), true);
  for (const patch of [{ name: 'web_fetch' }, { running: true }, { error: 'HTTP Error 403' }, { error: 'yt-dlp HTTP 502' }]) {
    assert.equal(failedYtdlp403([{ ...failed, ...patch }]), false);
  }
  assert.equal(failedYtdlp403([failed, { ...failed, result: 'ok', error: '' }]), false);
  assert.equal(failedYtdlp403([failed, { ...failed, arguments:'{"url":"another"}', result:'ok', error:'' }]), true);
});

test('the final reply alone gates a single check per live turn and simultaneous checks coalesce', async () => {
  let n = 0;
  const check = createYtdlpCheck(async () => { n++; return { update_available: true }; });
  const run = { messages: [reply] };
  assert.equal(check(run, { role: 'assistant', tool_trace: [] }), null);
  assert.equal(check({ controller: { signal: { aborted: true } } }, reply), null);
  const result = check(run, reply);
  assert.equal(check({}, reply), result);
  assert.equal((await result).update_available, true);
  assert.equal(check(run, reply), null);
  assert.equal(n, 1);
});

test('automatic checks only GET the local endpoint; writes require explicit update or rollback', async t => {
  const calls = [];
  t.mock.method(globalThis, 'fetch', async (url, opts) => {
    calls.push([url, opts.method, opts.mode, opts.redirect]);
    return { ok: true, json: async () => ({ current: 'version' }) };
  });
  await createYtdlpCheck()({}, reply);
  assert.deepEqual(calls, [['/api/media/yt-dlp?check=1','GET','same-origin','error']]);
  await requestYtdlp('update');
  await requestYtdlp('rollback');
  assert.equal(calls[1][1], 'POST');
  assert.equal(calls[2][1], 'POST');
  await assert.rejects(requestYtdlp('http://example.invalid'));
  assert.equal(calls.length, 3);
});
