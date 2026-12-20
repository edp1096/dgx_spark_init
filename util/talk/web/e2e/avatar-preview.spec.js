import { test, expect } from '@playwright/test';

test('enlarges both avatars, closes with Escape, and keeps profile settings accessible', async ({ page, request }) => {
  const session = await (await request.post('/api/sessions', { data: { title: 'Avatar preview' } })).json();
  try {
    await page.route('**/api/sessions/*/messages', route => route.fulfill({ json: [
      { id: 10001, role: 'user', content: '안녕', status: 'completed', attachments: [] },
      { id: 10002, role: 'assistant', content: '반갑습니다.', status: 'completed', attachments: [] },
    ] }));
    await page.goto('/');
    const user = page.getByRole('button', { name: '사용자 아바타 크게 보기', exact: true });
    await user.click();
    let dialog = page.getByRole('dialog', { name: /아바타 크게 보기/ });
    await expect(dialog.locator('img')).toHaveAttribute('src', '/avatars/person-blue.png');
    await dialog.getByText('원본 전체 보기').click();
    await expect(dialog.locator('img')).toHaveCSS('object-fit','contain');
    await dialog.getByText('프로필 보기').click();
    await expect(dialog.locator('.avatar-frame')).toBeVisible();
    await page.keyboard.press('Escape');
    await expect(dialog).toHaveCount(0);
    await expect(user).toBeFocused();
    await page.getByRole('button', { name: 'AI 아바타 크게 보기', exact: true }).last().click();
    await expect(dialog.locator('img')).toHaveAttribute('src', '/avatars/spark.png');
    await page.setViewportSize({ width: 390, height: 760 });
    const box = await dialog.boundingBox();
    expect(box.width).toBeLessThanOrEqual(390);
    expect(box.height).toBeLessThanOrEqual(736);
    await dialog.getByRole('button', { name: '프로필 설정', exact: true }).click();
    await expect(page.getByRole('dialog', { name: '설정', exact: true })).toBeVisible();
    await expect(page.getByRole('dialog', { name: /아바타 크게 보기/ })).toHaveCount(0);
  } finally { await request.delete(`/api/sessions/${session.id}`); }
});

test('stores independent profile framing and applies it after reload', async ({page, request}) => {
  const original = await (await request.get('/api/config')).json();
  try {
    await page.goto('/');
    await page.locator('.settings-button').click();
    await page.getByRole('tab', {name:'프로필',exact:true}).click();
    const open = page.getByRole('button', {name:'표시 영역 조절'});
    await open.click();
    const zoom = page.getByRole('slider',{name:'사진 확대'});
    async function dragZoom() {
      await zoom.scrollIntoViewIfNeeded();
      const { x, y, width, height } = await zoom.boundingBox();
      expect(width).toBeGreaterThan(150);
      expect(height).toBeGreaterThanOrEqual(36);
      await page.mouse.move(x + 8, y + height / 2);
      await page.mouse.down();
      await page.mouse.move(x + width / 2, y + height / 2, { steps: 8 });
      await page.mouse.up();
      await expect(zoom).toHaveValue('3.5');
      await expect(page.locator('.crop:visible output')).toHaveText('350%');
    }
    await dragZoom();
    await zoom.press('End');
    const frame = page.getByRole('button',{name:'사진 위치 조절'});
    await frame.scrollIntoViewIfNeeded();
    const box = await frame.boundingBox();
    expect(box.width).toBeGreaterThan(150);
    await page.mouse.move(box.x+80,box.y+80);
    await page.mouse.down();
    await page.mouse.move(box.x+120,box.y+120);
    await page.mouse.up();
    await page.getByRole('button',{name:'내 프로필',exact:true}).click();
    await open.click();
    await zoom.press('ArrowRight');
    await frame.press('ArrowDown');
    await page.getByRole('button',{name:'전체 맞춤',exact:true}).click();
    await expect(zoom).toBeHidden();
    await page.getByRole('button',{name:'영역 선택',exact:true}).click();
    await expect(zoom).toHaveValue('1.05');
    await page.getByRole('button',{name:'전체 맞춤',exact:true}).click();
    await page.getByRole('button',{name:'저장',exact:true}).click();
    await expect.poll(async()=> (await (await request.get('/api/config')).json()).appearance.user_crop.zoom).toBe(1.05);
    const a=(await (await request.get('/api/config')).json()).appearance;
    expect(a.assistant_crop.zoom).toBe(6);
    expect(a.assistant_crop.x).toBeLessThan(0.5);
    expect(a.user_crop.fit).toBe(true);
    expect(a.assistant_crop.fit).toBe(false);
    expect(a.user_crop.y).toBeLessThan(0.5);
    await page.reload();
    await expect(page.locator('.brand .avatar-picture')).toHaveCSS('width','168px');
    await page.setViewportSize({width:390,height:700});
    if (!await page.locator('.settings-button').isVisible()) await page.locator('.sidebar-toggle').click();
    await page.locator('.settings-button').click();
    await page.getByRole('tab', {name:'프로필',exact:true}).click();
    await open.click();
    await page.getByRole('button',{name:'위치와 확대 초기화'}).click();
    await expect(zoom).toHaveValue('1');
    await dragZoom();
    expect(await page.locator('.settings-modal').evaluate(el=>el.scrollWidth<=el.clientWidth)).toBeTruthy();
  } finally {await request.put('/api/config',{data:original});}
});
