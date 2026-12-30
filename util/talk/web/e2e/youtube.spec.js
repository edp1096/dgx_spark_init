import { test,expect } from '@playwright/test';
test('YouTube setup provides links and current callback',async({page,baseURL})=>{
 await page.goto('/');
 await page.locator('.settings-button').click();
 await page.getByRole('tab',{name:'시스템',exact:true}).click();
 await page.locator('.settings-tab-panel.active .settings-section-navigation').getByRole('button',{name:'시작·연결',exact:true}).click();
 await expect(page.locator('#yt-redirect')).toHaveValue(baseURL+'/api/youtube/callback');
 await expect(page.locator('fieldset').filter({has:page.locator('#yt-redirect')}).last().locator('a[href^="https://console.cloud.google.com"]')).toHaveCount(5);
 await expect(page.getByRole('button',{name:'채널 연결',exact:true})).toBeDisabled();
});
test('video review requires explicit approval',async({page,request})=>{
 const session=await (await request.post('/api/sessions',{data:{title:'yt'}})).json();
 let sent;
 await page.route('**/api/youtube/*',route=>{
 const op=route.request().url().split('/').at(-1);
 if(op==='upload')sent=route.request().postDataJSON();
 return route.fulfill({json:({status:{connected:true,channel:'id',name:'Test channel'},draft:{Title:'Hello',Description:'World',Tags:'test'},progress:sent?{Status:'completed',Input:sent,Video:'abc'}:{},upload:true})[op]});
 });
 await page.route('**/api/sessions/'+session.id+'/messages',route=>route.fulfill({json:[{id:1,role:'assistant',content:'영상 준비 완료',status:'completed',created_at:new Date().toISOString(),attachments:[{id:'vid',name:'test.mp4',mime:'video/mp4',url:'/test.mp4'}]}]}));
 await page.goto('/');
 await page.getByRole('button',{name:'YouTube 업로드',exact:true}).first().click({timeout:6000});
 const dialog=page.getByRole('dialog',{name:'YouTube 업로드 검토'});
 await expect(dialog.getByLabel('제목')).toHaveValue('Hello',{timeout:3000});
 expect(sent).toBeUndefined();
 await dialog.getByRole('button',{name:'승인하고 업로드'}).click();
 await expect(dialog.getByText(/업로드 완료/)).toBeVisible();
 expect(sent).toMatchObject({Channel:'id',Privacy:'private',Approve:true,ID:'vid'});
});
test('YouTube setup link opens usable credentials directly',async({page})=>{
 await page.goto('/#youtube');
 await expect(page.getByLabel('클라이언트 ID',{exact:true})).toBeEnabled();
 await expect(page.getByLabel('클라이언트 보안 비밀번호',{exact:true})).toBeEnabled();
 await expect(page.locator('#youtube-account')).toBeInViewport();
});

test('LAN phone uses server channel without pairing',async({page,baseURL})=>{
 const lan='http://192.168.100.61:8585';
 await page.setViewportSize({width:390,height:844});
 await page.route(lan+'/**',route=>{
   const url=new URL(route.request().url());
   return route.continue({url:baseURL+url.pathname+url.search});
 });
 await page.route('**/api/youtube/status',route=>route.fulfill({json:{connected:true,name:'Demo',channel:'id'}}));
 await page.goto(lan+'/#youtube');
 await expect(page.locator('#youtube-account')).toContainText('Demo');
 await expect(page.locator('#youtube-account input')).toHaveCount(0);
});
test('LAN inputs transfer only to the local credential form', async({page,context,baseURL})=>{
 const lan='http://192.168.100.61:8585', local='http://localhost:8585';
 let leaked=false;
 await context.route('**/*',async route=>{
   const req=route.request(),url=new URL(req.url());
   if(req.url().includes('dummy-secret')||req.postData()?.includes('dummy-secret')) leaked=true;
   if(url.pathname==='/api/youtube/origin')return route.fulfill({json:{target:lan}});
   if(url.pathname==='/api/youtube/status')return route.fulfill({json:{connected:false}});
   if([lan,local].includes(url.origin))return route.continue({url:baseURL+url.pathname+url.search});
   return route.continue();
 });
 await page.goto(lan+'/#youtube');
 await page.getByLabel('클라이언트 ID',{exact:true}).fill('test.apps.googleusercontent.com');
 await page.getByLabel('클라이언트 보안 비밀번호').fill('dummy-secret');
 const opened=page.waitForEvent('popup');
 await page.getByText('로컬 인증 창 열기').click();
 const popup=await opened;
 await expect(popup.getByLabel('클라이언트 보안 비밀번호')).toHaveValue('dummy-secret');
 await expect(popup.getByRole('button',{name:'채널 연결',exact:true})).toBeEnabled();
 await expect(page.getByLabel('클라이언트 보안 비밀번호')).toHaveValue('');
 expect(leaked).toBe(false);
});
