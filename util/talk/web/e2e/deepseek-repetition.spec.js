import { expect, test } from '@playwright/test';
import { createServer } from 'node:http';
import { selectOption, expectControlValue } from './select-helpers.js';

test('DeepSeek settings persist, streamed repetition is rolled back across reload and retries once', async ({ page, request }) => {
  const original = await (await request.get('/api/config')).json();
  const calls = [];
  const id = 'DeepSeek-V4.1-Flash-TF';
  const stalled = Promise.withResolvers();
  const retry = Promise.withResolvers();
  const backend = createServer(async (req, res) => {
    let raw = '';
    for await (const part of req) raw += part;
    const payload = JSON.parse(raw || '{}');
    if (!payload.stream) {
      res.setHeader('Content-Type', 'application/json');
      res.end(JSON.stringify({
        data: [{ id, capabilities: { penalties: true, repetition_penalty: true } }],
        choices: [{ message: { content: '복구 확인' } }],
      }));
      return;
    }
    calls.push(payload);
    res.setHeader('Content-Type', 'text/event-stream');
    const send = (content, finish_reason) => res.write('data: ' + JSON.stringify({ choices: [{ delta: { content }, finish_reason }] }) + '\n\n');
    if (calls.length === 1) {
      send('버려질 초안');
      await stalled.promise;
      send('ㅋ'.repeat(48), 'stop');
    } else {
      send('다시 작성한 ');
      await retry.promise;
      send('최종 답변', 'stop');
    }
    res.end('data: [DONE]\n\n');
  });
  await new Promise(resolve => backend.listen(0, '127.0.0.1', resolve));
  let session;
  try {
    const cfg = structuredClone(original);
    cfg.runtime.mode = 'external';
    Object.assign(cfg.model, {
      endpoint: 'http://127.0.0.1:' + backend.address().port,
      model_type: 'deepseek-v4',
      default_model: id,
      reasoning_effort: 'off',
      deepseek_penalties: { mode: 'off', repetition_penalty: 1, frequency_penalty: 0 },
    });
    cfg.tools.enabled = cfg.tts.enabled = cfg.asr.enabled = false;
    expect((await request.put('/api/config', { data: cfg })).ok()).toBeTruthy();
    session = await (await request.post('/api/sessions', { data: { title: '반복 복구 확인', reasoning_effort: 'off' } })).json();
    await page.goto('/');
    await page.locator('.settings-button').click();
    const mode = page.getByRole('combobox', { name: 'DeepSeek 패널티 적용', exact: true });
    await expectControlValue(mode, 'off');
    await selectOption(mode, 'retry');
    await page.getByLabel('반복 패널티', { exact: true }).fill('1.03');
    await page.getByLabel('빈도 패널티', { exact: true }).fill('0.04');
    await page.getByRole('button', { name: '저장', exact: true }).click();
    await expect.poll(async () => (await (await request.get('/api/config')).json()).model.deepseek_penalties)
      .toEqual({ mode: 'retry', repetition_penalty: 1.03, frequency_penalty: 0.04 });
    await page.reload();
    const box = page.locator('.composer textarea');
    await box.fill('테스트 질문');
    await box.press('Enter');
    const messages = page.locator('.messages');
    await expect(messages).toContainText('버려질 초안');
    await page.reload();
    await expect(messages).toContainText('버려질 초안');
    stalled.resolve();
    await expect(messages).toContainText('다시 작성한');
    await expect(messages).not.toContainText('버려질 초안');
    await page.reload();
    await expect(messages).toContainText('다시 작성한');
    await expect(messages).not.toContainText('버려질 초안');
    retry.resolve();
    await expect(messages).toContainText('다시 작성한 최종 답변');
    await expect.poll(async () => {
      const stored = await (await request.get('/api/sessions/' + session.id + '/messages')).json();
      return stored.at(-1)?.content;
    }).toBe('다시 작성한 최종 답변');
    expect(calls).toHaveLength(2);
    expect(calls[0].frequency_penalty).toBeUndefined();
    expect(calls[0].repetition_penalty).toBeUndefined();
    expect(calls[1]).toMatchObject({ frequency_penalty: 0.04, repetition_penalty: 1.03 });
    expect(JSON.stringify(calls[1].messages)).not.toContain('버려질 초안');
  } finally {
    stalled.resolve();
    retry.resolve();
    if (session) await request.delete('/api/sessions/' + session.id);
    await request.put('/api/config', { data: original });
    backend.closeAllConnections();
    await new Promise(resolve => backend.close(resolve));
  }
});

test('the Mia YAQA engine toggle preserves its deployment and checkpoint', async ({ page, request }) => {
  const original = await (await request.get('/api/config')).json();
  const cfg = structuredClone(original);
  const component = cfg.runtime.catalog.components.find(c => c.id === 'ds41');
  Object.assign(component.runtime_options, {
    DSV41_RUNTIME: 'mia-yaqa', DSV41_VISION: '0', MODEL_VARIANT: 'abliterated', MTP_TOKENS: 'auto',
  });
  const options = structuredClone(component.runtime_options);
  // Isolate editing from any real container with the same name. The Go
  // controller independently tests validation and active-deployment locks.
  let saved;
  await page.route('**/api/config', async route => {
    if (route.request().method() === 'PUT') {
      saved = route.request().postDataJSON();
      await route.fulfill({ json: { config: saved, restart_required: false } });
    } else {
      await route.fulfill({ json: cfg });
    }
  });
  await page.goto('/');
  await page.locator('.settings-button').click();
  await page.getByRole('tab', { name: '시스템' }).click();
  await page.getByRole('button', { name: 'AI 세트', exact: true }).click();
  const editor = page.locator('.set-editor');
  await selectOption(editor.getByLabel('편집할 세트'), 'ds41');
  const service = editor.locator('.service-card').filter({ hasText: component.name }).first();
  await service.locator(':scope > summary').click();
  await service.getByText('실행·포트 상세 설정', { exact: true }).click();
  const mode = service.getByRole('combobox', { name: 'TensorFold 패널티 지원', exact: true });
  await expectControlValue(mode, '1');
  await selectOption(mode, '0');
  await page.getByRole('button', { name: '저장', exact: true }).click();
  await expect.poll(() => saved?.runtime.catalog.bundles.find(b => b.id === 'ds41').bindings?.ds41?.runtime_options)
    .toMatchObject({ ...options, DSV41_PENALTIES: '0' });
});
