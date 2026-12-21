import {reviewVideo} from "./youtube.js";
export async function getActiveChat(sessionId) {
  const response = await fetch(`/api/chat/active?session_id=${encodeURIComponent(sessionId)}`, { signal: AbortSignal.timeout(5000) });
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}
export async function resumeChat(sessionId, turnId, signal, handlers) {
  const response = await fetch(`/api/chat/active/events?session_id=${encodeURIComponent(sessionId)}&turn_id=${encodeURIComponent(turnId)}`, { signal });
  if (response.status === 404) return; // Completed between discovery and subscription.
  return consumeSSE(response, handlers);
}
export async function cancelChat(sessionId, turnId) {
  const response = await fetch('/api/chat/active/cancel', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id: sessionId, turn_id: turnId }), signal: AbortSignal.timeout(5000) });
  if (!response.ok && response.status !== 404) throw new Error(await response.text());
}
export async function streamChat(sessionId, content, attachments, model, reasoningEffort, toolsEnabled, signal, handlers) {
  const response = await fetch('/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ submission_delay_ms: handlers.submissionDelayMS?.() || 0, session_id: sessionId, content, attachments, model, reasoning_effort: reasoningEffort, tools_enabled: toolsEnabled }), signal });
  return consumeSSE(response, handlers);
}
export async function retryMessage(messageId, model, reasoningEffort, toolsEnabled, userVariant, signal, handlers) {
  const response = await fetch(`/api/messages/${messageId}/retry`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ submission_delay_ms: handlers.submissionDelayMS?.() || 0, model, reasoning_effort: reasoningEffort, tools_enabled: toolsEnabled, user_variant: userVariant }), signal });
  return consumeSSE(response, handlers);
}
export async function editMessage(messageId, content, attachments, model, reasoningEffort, toolsEnabled, signal, handlers) {
  const response = await fetch(`/api/messages/${messageId}/edit`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ submission_delay_ms: handlers.submissionDelayMS?.() || 0, content, attachments, model, reasoning_effort: reasoningEffort, tools_enabled: toolsEnabled }), signal });
  return consumeSSE(response, handlers);
}
export async function consumeSSE(response, handlers) {
  if (!response.ok) throw new Error((await response.text()) || `HTTP ${response.status}`);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let completed = false;
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const events = buffer.split('\n\n');
    buffer = events.pop() || '';
    for (const block of events) {
      const event = block.match(/^event:\s*(.+)$/m)?.[1] || 'message';
      const raw = block.match(/^data:\s*(.+)$/m)?.[1];
      if (!raw) continue;
      const data = JSON.parse(raw);
      if (event === 'response_status') handlers.responseStatus?.(data);
      if (event === 'turn_started') handlers.turnStarted?.(data);
      if (event === 'user_avatar') handlers.userAvatar?.(data);
      if (event === 'assistant_avatar') handlers.assistantAvatar?.(data);
      if (event === 'session_title') handlers.sessionTitle?.(data);
      if (event === "shorts_series") window.dispatchEvent(new CustomEvent("shorts-series",{detail:data}));
      if (event === "youtube_review") reviewVideo(data.session,data.item);
      if (event === 'session_folder') handlers.sessionFolder?.(data);
      if (event === 'steering_applied') handlers.steeringApplied?.(data);
      if (event === 'generation_begin') handlers.generationBegin?.(data);
      if (event === 'generation_discard') handlers.generationDiscard?.();
      if (event === 'delta') handlers.delta?.(data.delta || '');
      if (event === 'reasoning') handlers.reasoning?.(data.delta || '');
      if (event === 'tool_start') handlers.toolStart?.(data);
      if (event === 'tool_approval') handlers.toolApproval?.(data);
      if (event === 'tool_approval_resolved') handlers.toolApprovalResolved?.(data);
      if (event === 'tool_execution') handlers.toolExecution?.(data);
      if (event === 'tool_output') handlers.toolOutput?.(data);
      if (event === 'tool_result') handlers.toolResult?.(data);
      if (event === 'artifact_updated') handlers.artifactUpdated?.(data);
      if (event === 'media_attached') handlers.mediaAttached?.(data);
      if (event === 'ssh_grant_changed') handlers.sshGrantChanged?.(data);
      if (event === 'workflow') handlers.workflow?.(data);
      if (event === 'context') handlers.context?.(data);
      if (event === 'performance') handlers.performance?.(data);
      if (event === 'error') throw new Error(data.error || '응답 오류');
      if (event === 'done') { completed = true; handlers.done?.(); }
    }
  }
  if (!completed) throw new Error('완료 신호 없이 응답 연결이 끊겼습니다. 생성된 내용이 불완전할 수 있습니다.');
}

export async function steerChat(sessionId, turnId, inputId, content) {
  const response = await fetch('/api/chat/steer', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id: sessionId, turn_id: turnId, input_id: inputId, content }) });
  if (!response.ok) throw new Error((await response.text()) || `HTTP ${response.status}`);
  return response.json();
}
