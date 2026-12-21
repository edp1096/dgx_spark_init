import { test, expect } from '@playwright/test';
import { apiExamples } from '../src/lib/external-api.js';

test('external API examples follow the current host and chosen operation', async ({page,baseURL,context}) => {
  await context.grantPermissions(['clipboard-read','clipboard-write']);
  await page.goto('/');
  await page.locator('.settings-button').click();
  await page.getByRole('tab',{ name:'시스템',exact:true }).click();
  await page.locator('.settings-tab-panel.active .settings-section-navigation').getByRole('button',{name:'시작·연결',exact:true}).click();
  const guide=page.locator('.api-guide');
  await guide.locator('summary').click();
  for (const op of apiExamples) {
    await guide.locator('select').selectOption({ label:op.name });
    await expect(guide.locator('pre').first()).toContainText(baseURL+'/v1/'+op.path);
    await expect(guide.locator('pre')).toHaveCount(op.group ? 1 : 5);
    if (!op.group) {
      const toggle = guide.getByRole('checkbox');
      await toggle.check();
      await expect(guide.locator('pre')).toHaveCount(1);
      await expect(guide.locator('pre')).toContainText('"stream":false');
      await expect(guide.locator('pre')).toContainText('-o '+op.out);
      await toggle.uncheck();
    }
  }
  await guide.getByText('예시 복사').click();
  expect(await page.evaluate(()=>navigator.clipboard.readText())).toEqual(await guide.locator('pre').first().textContent());
  await page.setViewportSize({width:390,height:800});
  expect(await guide.evaluate(el=>el.scrollWidth-el.clientWidth)).toBeLessThanOrEqual(1);
});
