import { expect, test } from '@playwright/test';
import { selectOption, expectControlValue } from './select-helpers.js';

test('EXL3 SC changes only the selected deployment, preserving the original pack', async ({ page, request }) => {
  const cfg = await (await request.get('/api/config')).json();
  const id = 'qwen38fn_exl3';
  const component = cfg.runtime.catalog.components.find(c => c.id === id);
  expect(component.model_presentation.weights.map(w => w.id)).toEqual(['abliterated', 'sc268', 'sc268-mtp4']);
  const original = cfg.runtime.catalog.bundles.find(b => b.id === id);
  let saved;
  await page.route('**/api/config', async route => {
    if (route.request().method() === 'PUT') {
      saved = route.request().postDataJSON();
      await route.fulfill({json: {config: saved, restart_required: false}});
    } else {
      await route.fulfill({json: cfg});
    }
  });
  await page.goto('/');
  await page.locator('.settings-button').click();
  await page.getByRole('tab', {name: '시스템'}).click();
  await page.getByRole('button', {name: 'AI 세트', exact: true}).click();
  const editor = page.locator('.set-editor');
  await selectOption(editor.getByLabel('편집할 세트'), id);
  const service = editor.locator('.service-card').filter({hasText: component.endpoint}).first();
  await service.locator(':scope > summary').click();
  await service.getByText('실행·포트 상세 설정', {exact: true}).click();
  const picker = service.getByRole('combobox', {name: 'Qwen EXL3 가중치', exact: true});
  await expectControlValue(picker, 'abliterated');
  await selectOption(picker, 'sc268');
  await expect(service.locator(':scope > summary')).toContainText('MTP 2.5bit');
  await selectOption(picker, 'sc268-mtp4');
  await expect(service.locator(':scope > summary')).toContainText('MTP 4bit');
  await page.getByRole('button', {name: '저장', exact: true}).click();
  await expect.poll(() => saved?.runtime?.catalog?.bundles.find(b => b.id === id)?.bindings?.[id]?.runtime_options)
    .toEqual({MODEL_VARIANT: 'sc268-mtp4'});
  const updated = saved.runtime.catalog.bundles.find(b => b.id === id);
  expect(updated.model_id).toBe(original.model_id);
  expect(updated.components).toEqual(original.components);
  expect(saved.runtime.catalog.components.find(c => c.id === id).runtime_options).toEqual(component.runtime_options);
});

test('preparation defaults to the deployed SC checkpoint without downloading weights', async ({page, request}) => {
  const cfg = await (await request.get('/api/config')).json();
  const id = 'qwen38fn_exl3';
  const bundle = cfg.runtime.catalog.bundles.find(b => b.id === id);
  bundle.bindings ||= {};
  bundle.bindings[id] = {runtime_options: {MODEL_VARIANT: 'sc268-mtp4'}};
  await page.route('**/api/config', route => route.fulfill({json: cfg}));
  await page.goto('/');
  await page.locator('.settings-button').click();
  await page.getByRole('tab', {name: '시스템'}).click();
  await page.getByRole('button', {name:'모델 준비', exact:true}).click();
  const panel = page.locator('fieldset').filter({has: page.locator('legend', {hasText:'모델 준비'})}).first();
  await selectOption(panel.getByRole('combobox').nth(0), id);
  const weights = panel.getByRole('combobox').nth(1);
  await expectControlValue(weights, 'sc268-mtp4');
  await expect(panel).toContainText('turboderp/Qwen3.8-Flash-Next-exl3');
  await expect(panel).toContainText('alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF');
  await selectOption(weights, 'abliterated');
  await expect(panel).not.toContainText('turboderp/');
  await expect(panel).not.toContainText('RCO-Strata-GGUF');
});
