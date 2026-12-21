import {test,expect} from '@playwright/test';
test('schedule preview keeps selection order and waits for approval',async({page})=>{
 const topics=[1,2].map(id=>({id,project:1,title:'영상 '+id,status:'ready',category:'창작',brief:'산문',source:'창작'}));
 let approved=0;
 await page.route('**/api/series',r=>r.fulfill({json:{projects:[{id:1,name:'테스트',goal:365}],topics}}));
 await page.route('**/api/youtube/*',r=>{
   const action=r.request().url().split('/').at(-1),body=r.request().postDataJSON();
   if(action==='status')return r.fulfill({json:{connected:true,name:'테스트 채널',channel:'test'}});
   expect(body.IDs).toEqual([2,1]);
   if(action==='calendar')return r.fulfill({json:{slots:[],posts:body.IDs.map((id,i)=>({Title:'영상 '+id,PublishAt:'2030-12-2'+i+'T09:00:00+09:00',Description:'',Tags:''}))}});
   expect(action).toBe('schedule');expect(body.Approve).toBe(true);approved++;
   return r.fulfill({json:true});
 });
 await page.goto('/');
 await page.getByRole('button',{name:/쇼츠 프로젝트/}).click();
 await expect(page.getByRole('checkbox',{name:'영상 1'})).toHaveCount(0);
 await page.getByRole('button',{name:'검토 대기 2',exact:true}).click();
 for(const id of [2,1])await page.getByRole('checkbox',{name:'영상 '+id}).check();
 await page.getByText('연속 예약',{exact:true}).click();
 const modal=page.getByRole('dialog',{name:'YouTube 연속 예약'});
 await expect(modal.getByLabel('제목').first()).toHaveValue('영상 2');
 const send=modal.getByRole('button',{name:/일괄 승인/});
 await expect(send).toBeDisabled();expect(approved).toBe(0);
 await modal.getByLabel(/공개 일정을 확인/).check();await send.click();
 await expect(modal).toContainText('전송을 시작했습니다');expect(approved).toBe(1);
});
