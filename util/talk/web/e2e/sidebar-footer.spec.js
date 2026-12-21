import { test, expect } from '@playwright/test';
test('project, library and settings share one row without clipping',async({page})=>{
 for(const [width,sidebar] of [[1280,260],[1280,190],[1280,225],[1280,480],[390,260],[320,260]]){
  await page.setViewportSize({width,height:800});
  await page.addInitScript(w=>localStorage.setItem('sparktalk.sidebar-width',String(w)),sidebar);
  await page.goto('/');
  if(width<720)await page.getByRole('button',{name:'사이드바 열기 또는 닫기'}).click();
  const bar=page.locator('.sidebar-footer-actions');
  await expect(bar).toBeVisible();
  const buttons=bar.locator('button');
  await expect(buttons).toHaveCount(3);
  const result=await bar.evaluate(b=>[b.scrollWidth-b.clientWidth,...Array.from(b.children,c=>c.scrollWidth-c.clientWidth),new Set(Array.from(b.children,c=>c.offsetTop)).size]);
  expect(result,String(width)+" "+sidebar).toEqual([0,0,0,0,1]);
 }
});
