import test from 'node:test';
import assert from 'node:assert/strict';
import { createStreamHandlers } from './chat-stream.js';

test('stream handlers update one assistant message and publish every event', () => {
  const message = { content: '', reasoning_content: '', tool_trace: [], activity: '' };
  let publishes = 0;
  const handlers = createStreamHandlers(message, () => { publishes += 1; });

  handlers.reasoning('생각');
  handlers.toolStart({ id: 'one', name: 'web_search' });
  handlers.toolResult({ id: 'one', result: '검색 결과' });
  handlers.delta('답변');

  assert.equal(message.reasoning_content, '생각');
  assert.equal(message.content, '답변');
  assert.equal(message.tool_trace[0].result, '검색 결과');
  assert.equal(message.activity, 'answer');
  assert.equal(publishes, 4);
});

test('SSH tool approval and raw output update the active tool', () => {
  const message = { content: '', reasoning_content: '', tool_trace: [], activity: '' };
  const handlers = createStreamHandlers(message, () => {});
  handlers.toolStart({ id: 'ssh-one', name: 'ssh_exec', arguments: '{"host":"dgx-main"}' });
  handlers.toolApproval({ id: 'ssh-one', approval_id: 'approval-1', command: 'nvidia-smi', host_name: 'DGX Spark' });
  assert.equal(message.tool_trace[0].approval_required, true);
  handlers.toolApprovalResolved({ id: 'ssh-one', approved: true });
  handlers.toolExecution({ id: 'ssh-one', status: 'running' });
  handlers.toolOutput({ id: 'ssh-one', stream: 'stdout', delta: 'GPU OK\n' });
  handlers.toolResult({ id: 'ssh-one', result: '{"exit_code":0}' });
  assert.equal(message.tool_trace[0].approval_required, false);
  assert.equal(message.tool_trace[0].approved, true);
  assert.equal(message.tool_trace[0].output, 'GPU OK\n');
  assert.equal(message.tool_trace[0].running, false);
});

import {consumeSSE} from '../api/chat.js';

function response(events){
 const encoded=new TextEncoder().encode(events);
 return new Response(new ReadableStream({start(c){for(let i=0;i<encoded.length;i+=7)c.enqueue(encoded.slice(i,i+7));c.close();}}));
}
test('chat stream requires explicit completion and preserves interrupted code',async()=>{
 let text='',done=false;
 const partial='event: delta\ndata: {"delta":"func main() { 한글"}\n\n';
 await assert.rejects(consumeSSE(response(partial),{delta:t=>text+=t,done:()=>done=true}),/완료 신호 없이/);
 assert.equal(text,'func main() { 한글');assert.equal(done,false);
 await consumeSSE(response(partial+'event: done\ndata: {}\n\n'),{done:()=>done=true});
 assert.equal(done,true);
});
test('backend limit remains an error even if a done event follows',async()=>{
 let done=false;
 await assert.rejects(consumeSSE(response('event: error\ndata: {"error":"출력 한도"}\n\nevent: done\ndata: {}\n\n'),{done:()=>done=true}),/출력 한도/);
 assert.equal(done,false);
});

test('steering events are decoded separately from generated content', async () => {
  let turn, inputs, answer='';
  await consumeSSE(response('event: turn_started\ndata: {"turn_id":"run-one","accepting":true}\n\nevent: steering_applied\ndata: [{"id":"input-one","content":"수정 지시"}]\n\nevent: delta\ndata: {"delta":"새 답변"}\n\nevent: done\ndata: {}\n\n'), {
    turnStarted: data => { turn=data; }, steeringApplied: data => { inputs=data; }, delta: text => { answer+=text; },
  });
  assert.equal(turn.turn_id,'run-one');assert.equal(inputs[0].content,'수정 지시');assert.equal(answer,'새 답변');
});


test('session title events stay separate from the assistant answer', async () => {
  let title, answer = '';
  await consumeSSE(response('event: session_title\ndata: {"session_id":"chat-one","title":"GPU 의미 검색","changed":true}\n\nevent: delta\ndata: {"delta":"27입니다."}\n\nevent: done\ndata: {}\n\n'), {
    sessionTitle: data => { title = data; }, delta: text => { answer += text; },
  });
  assert.deepEqual(title, { session_id: 'chat-one', title: 'GPU 의미 검색', changed: true });
  assert.equal(answer, '27입니다.');
});

test('session folder events stay separate from the assistant answer', async () => {
  let folder, answer = '';
  await consumeSSE(response('event: session_folder\ndata: {"session_id":"chat-one","group_id":"news","changed":true}\n\nevent: delta\ndata: {"delta":"뉴스 폴더로 옮겼습니다."}\n\nevent: done\ndata: {}\n\n'), {
    sessionFolder: data => { folder = data; }, delta: text => { answer += text; },
  });
  assert.deepEqual(folder, { session_id: 'chat-one', group_id: 'news', changed: true });
  assert.equal(answer, '뉴스 폴더로 옮겼습니다.');
});

test('pre-token status is separate from generated text and performance', async () => {
  const message = { content: '', reasoning_content: '', tool_trace: [] };
  const handlers = createStreamHandlers(message, () => {});
  await consumeSSE(response('event: response_status\ndata: {"stage":"model_wait","label":"모델 첫 응답 대기 중"}\n\nevent: done\ndata: {}\n\n'), handlers);
  assert.equal(message.response_status.stage, 'model_wait');
  assert.equal(message.content, '');
  assert.equal(message.reasoning_content, '');
  assert.equal(message.performance, undefined);
  handlers.reasoning('생각 시작');
  assert.equal(message.activity, 'reasoning');
});

test('repetition retry rolls back only the failed generation during live or resumed streaming', async () => {
  const message = { content: '', reasoning_content: '', tool_trace: [] };
  const handlers = createStreamHandlers(message, () => {});
  const records = [
    ['generation_begin', { retry: false }],
    ['reasoning', { delta: '검색 준비' }],
    ['tool_start', { id: 'one', name: 'web_search' }],
    ['tool_result', { id: 'one', result: '검색 내용' }],
    ['generation_begin', { retry: false }],
    ['reasoning', { delta: '반복된 추론' }],
    ['delta', { delta: 'ㅋ'.repeat(36) }],
    ['generation_discard', {}],
    ['generation_begin', { retry: true }],
    ['delta', { delta: '최종 답변' }],
    ['done', {}],
  ];
  await consumeSSE(response(records.map(([kind, data]) => `event: ${kind}\ndata: ${JSON.stringify(data)}\n\n`).join('')), handlers);
  assert.equal(message.content, '최종 답변');
  assert.equal(message.reasoning_content, '검색 준비');
  assert.equal(message.response_status.stage, 'repetition_retry');
  assert.equal(message.tool_trace.length, 1);
  assert.equal(message.tool_trace[0].result, '검색 내용');
});

test('assistant avatar event does not become reply text', async () => {
  let avatar, text = '';
  await consumeSSE(response('event: assistant_avatar\ndata: {"session_id":"one","url":"/api/images/abc"}\n\nevent: done\ndata: {}\n\n'), {
    assistantAvatar: data => { avatar = data; }, delta: delta => {text += delta;},
  });
  assert.equal(avatar.url, '/api/images/abc');
  assert.equal(text, '');
});
