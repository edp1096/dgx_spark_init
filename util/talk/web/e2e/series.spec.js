import {test,expect} from '@playwright/test';
test('project library is independent of chat and searches RAG',async({page})=>{
 await page.goto('/');
 await page.getByRole('button',{name:/쇼츠 프로젝트/}).click();
 const dialog=page.getByRole('dialog',{name:'쇼츠 프로젝트'});
 await expect(dialog).toContainText('전체 소재 265개');
 await expect(dialog.getByLabel('상태',{exact:true})).toHaveValue('unused');
 await dialog.getByText('미사용 30편 선택').click();
 await expect(dialog).toContainText('해제 (30/30)');
 await dialog.getByText('다음',{exact:true}).click();
 await expect(dialog.locator('article input:checked')).toHaveCount(12);
 await dialog.getByText('미사용 7편 선택').click();
 await expect(dialog).toContainText('해제 (7/30)');
 await expect(dialog.getByText('선택 항목 대기열 추가')).toBeEnabled();
 const title=await dialog.locator('article strong').first().textContent();
 await dialog.getByPlaceholder('제목·내용·출처 검색').fill(title);
 await dialog.getByText('지식 검색').click();
 await expect(dialog.locator('article').first()).toContainText(title);
 await dialog.getByRole('button',{name:'후보 제외'}).first().click();
 await expect(dialog).toContainText('미사용 264');
 await dialog.getByLabel('상태',{exact:true}).selectOption('discarded');
 await dialog.getByRole('button',{name:'복원'}).click();
 await expect(dialog).toContainText('미사용 265');
 await dialog.getByText('새 프로젝트').click();
 await dialog.getByPlaceholder('프로젝트 이름').fill('독립 시리즈');
 await dialog.getByRole('button',{name:'생성',exact:true}).click();
 await expect(dialog).toContainText('전체 소재 0개');
});
test('import previews and saves tab-separated topics together',async({page})=>{
 await page.goto('/');
 await page.getByRole('button',{name:/쇼츠 프로젝트/}).click();
 const dialog=page.getByRole('dialog',{name:'쇼츠 프로젝트'});
 await dialog.getByRole('button',{name:'여러 소재 추가'}).click();
 await dialog.getByLabel('소재 여러 행').fill('새 분야\t테스트 첫 소재\t첫 번째 장면\n새 분야\t테스트 둘째 소재\t두 번째 장면');
 await dialog.getByRole('button',{name:'2건 확인 후 저장'}).click();
 await dialog.getByLabel('분류',{exact:true}).selectOption('새 분야');
 await expect(dialog.locator('article')).toHaveCount(2);
});

test('live repair stays visible under unused filter and advances to review',async({page})=>{
 const job={id:9,project:1,title:'테스트 영상',status:'producing',stage:'검수 후 재생성 2/4 · 4번 장면 · 추가 영상 1 생성 중',progress:66};
 await page.route('**/api/series',r=>r.fulfill({json:{projects:[{id:1,name:'테스트',goal:365}],topics:[job],live:{id:9,elapsed:3701,stage_elapsed:62}}}));
 await page.goto('/');
 await page.getByRole('button',{name:/쇼츠 프로젝트/}).click();
 const live=page.getByLabel('현재 제작 상황');
 await expect(live).toContainText('추가 영상 1 생성 중');
 await expect(live).toContainText('전체 경과 01:01:41 · 현재 단계 00:01:02');
 await expect(live.getByRole('progressbar')).toHaveAttribute('value','66');
 job.progress=74;job.stage='재검수 · 미리보기 검사';
 await expect(live).toContainText('재검수',{timeout:9000});
 await expect(live.getByRole('progressbar')).toHaveAttribute('value','74');
});

test('unlink scheduled video locally after confirmation only',async({page})=>{
 const item={id:2,project:1,title:'소포',video:'localtest01',status:'scheduled',local:true};
 let calls=0;
 await page.route('**/api/series',r=>{
  if(r.request().method()==='POST'){
   expect(r.request().postDataJSON()).toMatchObject({action:'unlink',project:1,ids:[2],video:'localtest01'});
   calls++;item.status='unused';item.video='';return r.fulfill({json:true});
  }
  return r.fulfill({json:{projects:[{id:1,name:'테스트',goal:365}],topics:[item]}});
 });
 await page.goto('/');
 await page.getByRole('button',{name:/쇼츠 프로젝트/}).click();
 await page.getByRole('button',{name:'예약 1',exact:true}).click();
 const remove=page.getByRole('button',{name:'로컬 영상 삭제'});
 page.once('dialog',d=>d.dismiss());await remove.click();expect(calls).toBe(0);
 page.once('dialog',d=>d.accept());await remove.click();
 await expect(remove).toHaveCount(0);expect(calls).toBe(1);
});

test('unused random batch and sequential batch respect filters and chat exclusions',async({page})=>{
 const topics=Array.from({length:12},(_,i)=>({id:i+1,title:'소재 '+(i+1),project:1,status:i===11?'ready':'unused',category:i===10?'명사 어록':'창작',brief:'',source:''}));
 await page.route('**/api/series',r=>r.fulfill({json:{projects:[{id:1,name:'test',goal:365}],topics}}));
 await page.goto('/');
 await page.getByRole('button',{name:/쇼츠 프로젝트/}).click();
 const mode=page.getByLabel('미사용 소재 선택 방식');
 await expect(mode).toHaveValue('random');
 await page.evaluate(()=>{Math.random=()=>0.999});
 await page.getByText('미사용 7편 선택').click();
 await expect(page.locator('article input:checked')).toHaveCount(7);
 await expect(page.locator('article strong').first()).toHaveText('소재 11');
 await mode.selectOption('sequential');
 await page.getByText('미사용 7편 선택').click();
 await expect(page.locator('article strong').first()).toHaveText('소재 1');
 await expect(page.getByRole('checkbox',{name:'소재 7',exact:true})).toBeChecked();
 await page.reload();
 await page.getByRole('button',{name:/쇼츠 프로젝트/}).waitFor();
 await page.evaluate(()=>{Math.random=()=>0.999;window.dispatchEvent(new CustomEvent('shorts-series',{detail:{mode:'produce',project:1,count:7,excludeQuotes:true}}))});
 await expect(page.locator('article strong').first()).toHaveText('소재 10');
 await expect(page.locator('article input:checked')).toHaveCount(7);
});

test('add while producing, drag, step and cancel in actual queue order',async({page})=>{
 const topics=['A','B','C','D','E'].map((title,i)=>({id:i+1,project:1,title,status:i?'unused':'producing',brief:'',category:'',source:''}));
 let order=[];
 await page.route('**/api/series',r=>{
  if(r.request().method()==='POST'){
   const {action,ids}=r.request().postDataJSON();
   if(action==='enqueue')order.push(...ids);
   if(action==='reorder'){
    const i=order.indexOf(ids[1]);order.splice(order.indexOf(ids[0]),1);order.splice(i,0,ids[0]);
   }
   if(action==='cancel')order=order.filter(id=>!ids.includes(id));
   for(const t of topics.slice(1)){t.queue_position=order.indexOf(t.id)+1;t.status=t.queue_position?'queued':'unused'}
   return r.fulfill({json:true});
  }
  return r.fulfill({json:{projects:[{id:1,name:'테스트',goal:365}],topics}});
 });
 await page.goto('/');
 await page.getByRole('button',{name:/쇼츠 프로젝트/}).click();
 const q=page.getByLabel('제작 대기열');
 const slots=q.locator('li div');
 await page.getByRole('checkbox',{name:'D',exact:true}).check();
 await page.getByRole('checkbox',{name:'B',exact:true}).check();
 await page.getByText('선택 항목 대기열 추가').click();
 await expect(slots).toHaveText(['D','B']);
 await page.getByRole('button',{name:'대기열 추가',exact:true}).first().click();
 await expect(slots).toHaveText(['D','B','C']);
 await q.locator('li').last().dragTo(q.locator('li').first());
 await expect(slots).toHaveText(['C','D','B']);
 await q.getByLabel('C 아래로').click();
 await expect(slots).toHaveText(['D','C','B']);
 await q.getByLabel('C 대기 취소').click();
 await expect(slots).toHaveText(['D','B']);
 await expect(page.getByLabel('현재 제작 상황')).toContainText('A');
});

test('idle queue waits for explicit start after adding and reloading',async({page})=>{
 const topic={id:5,project:1,title:'대기 테스트',status:'unused',brief:'',category:'',source:''};
 const actions=[];
 await page.route('**/api/series',r=>{
  if(r.request().method()==='POST'){
   const {action,ids}=r.request().postDataJSON();
   expect(ids).toEqual([5]);actions.push(action);
   topic.status=action==='enqueue'?'queued':'producing';
   return r.fulfill({json:true});
  }
  return r.fulfill({json:{projects:[{id:1,name:'테스트',goal:365}],topics:[topic]}});
 });
 const open=async()=>{await page.goto('/');await page.getByRole('button',{name:/쇼츠 프로젝트/}).click()};
 await open();
 const start=page.getByRole('button',{name:'제작 시작',exact:true});
 await expect(start).toBeDisabled();
 await page.getByRole('button',{name:'대기열 추가',exact:true}).click();
 await expect(start).toBeEnabled();
 await open();
 await expect(start).toBeEnabled();
 await expect(page.getByLabel('현재 제작 상황')).toHaveCount(0);
 expect(actions).toEqual(['enqueue']);
 await start.click();
 await expect(page.getByLabel('현재 제작 상황')).toContainText('대기 테스트');
 expect(actions).toEqual(['enqueue','start']);
});

test('script appears before audio, then updates without reopening',async({page})=>{
 const job={id:305,project:1,title:'대본 테스트',status:'producing',progress:18};
 const scene={narration:'첫 장면입니다.'};
 await page.route('**/api/series',r=>r.fulfill({json:{projects:[{id:1,name:'테스트',goal:365}],topics:[job]}}));
 await page.route('**/api/series/preview/305',r=>r.fulfill({json:{scenes:[scene]}}));
 await page.goto('/');
 await page.getByRole('button',{name:/쇼츠 프로젝트/}).click();
 await expect(page.getByText(scene.narration)).toBeVisible();
 await expect(page.getByLabel('1번 장면 음성')).toHaveCount(0);
 scene.audio='/api/series/preview/305/voice-0.wav?v=1';
 await expect(page.getByLabel('1번 장면 음성')).toBeVisible({timeout:9000});
});

test('stopped job opens saved speech on first click',async({page})=>{
 const item={id:305,project:1,title:'중지된 영상',status:'failed',local:true};
 await page.route('**/api/series',r=>r.fulfill({json:{projects:[{id:1,name:'테스트',goal:365}],topics:[item]}}));
 await page.route('**/api/series/preview/305',r=>r.fulfill({json:{scenes:[{narration:'대사',audio:'/api/series/preview/305/voice-0.wav?v=1'}]}}));
 await page.goto('/');
 await page.getByRole('button',{name:/쇼츠 프로젝트/}).click();
 await page.getByLabel('상태',{exact:true}).selectOption('failed');
 await page.getByText('대본 · 음성 미리보기').click();
 await expect(page.getByLabel('1번 장면 음성')).toBeVisible();
});

test('healing quotes filter by speaker and group before bulk selection',async({page})=>{
 await page.goto('/');
 await page.getByRole('button',{name:/쇼츠 프로젝트/}).click();
 const d=page.getByRole('dialog',{name:'쇼츠 프로젝트'});
 await d.getByLabel('분류',{exact:true}).selectOption('명사 어록');
 const f=d.getByLabel('국내 어록 인물');
 for(const name of ['성철스님','법륜스님','법상스님','김수환 추기경']){
  await f.selectOption(name);
  await expect(d.locator('article strong').first()).toContainText(name);
 }
 await f.selectOption('스님');
 await d.getByText('미사용 30편 선택').click();
 await expect(d.locator('article input:checked')).toHaveCount(12);
 await expect(d.locator('article strong')).toHaveText(Array(12).fill(/스님 · /));
 await f.selectOption('추기경');
 await expect(d.locator('article strong')).toHaveText(Array(12).fill(/추기경 · /));
});

test('audience, tone and subject narrow bulk selection and references',async({page})=>{
 const topics=['노년','청년','노년'].map((audience,i)=>({id:i+1,project:1,title:'필터 '+i,status:'unused',category:'따뜻한 하루',brief:'본문',source:'자료'+i,audience,tone:i===2?'힘찬 응원':'조용한 위로',subject:'마음'}));
 await page.route('**/api/series*',r=>{
  const p=new URL(r.request().url()).searchParams;
  return r.fulfill({json:p.has('library')?{rows:topics.filter(t=>t.audience===p.get('audience')&&t.tone===p.get('tone')),total:1}:{references:1,projects:[{id:1,name:'테스트',goal:365}],topics}});
 });
 await page.goto('/');
 await page.getByRole('button',{name:/쇼츠 프로젝트/}).click();
 const d=page.getByRole('dialog',{name:'쇼츠 프로젝트'});
 await d.getByLabel('대상',{exact:true}).selectOption('노년');
 await d.getByLabel('전달 방식').selectOption('조용한 위로');
 await d.getByLabel('주제',{exact:true}).selectOption('마음');
 await d.getByText('미사용 30편 선택').click();
 await expect(d.locator('article input:checked')).toHaveCount(1);
 await expect(d.locator('article strong')).toHaveText(['필터 0']);
 await d.getByRole('button',{name:'어록 자료실'}).click();
 await expect(d.getByRole('region',{name:'어록 자료실'})).toContainText('자료0');
 await d.getByLabel('대상',{exact:true}).selectOption('청년');
 await expect(d.getByRole('region',{name:'어록 자료실'})).toContainText('자료1');
 await expect(d.locator('article input:checked')).toHaveCount(0);
});
