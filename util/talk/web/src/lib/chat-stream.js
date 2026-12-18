import { appendToolOutput, finishTool, markToolExecution, requestToolApproval, resolveToolApproval, startTool } from './tool-trace.js';

export function createStreamHandlers(message, publish) {
  // One checkpoint per model request, also when replaying a resumed SSE stream.
  let checkpoint;
  return {
    generationBegin({ retry }) {
      checkpoint = { content: message.content, reasoning: message.reasoning_content };
      if (retry) {
        message.activity = 'reasoning';
        message.response_status = { stage: 'repetition_retry', label: '반복 감지 · 도구 재실행 없이 답변 다시 생성 중' };
        publish();
      }
    },
    generationDiscard() {
      if (!checkpoint) return;
      message.content = checkpoint.content;
      message.reasoning_content = checkpoint.reasoning;
      checkpoint = null;
      publish();
    },
    responseStatus(data) {
      message.response_status = data;
      publish();
    },
    performance(data) {
      message.performance = data;
      publish();
    },
    reasoning(delta) {
      message.activity = 'reasoning';
      message.reasoning_content += delta;
      publish();
    },
    delta(delta) {
      message.activity = 'answer';
      message.content += delta;
      publish();
    },
    toolStart(data) {
      startTool(message, data);
      publish();
    },
    toolApproval(data) {
      requestToolApproval(message, data);
      publish();
    },
    toolApprovalResolved(data) {
      resolveToolApproval(message, data);
      publish();
    },
    toolExecution(data) {
      markToolExecution(message, data);
      publish();
    },
    toolOutput(data) {
      appendToolOutput(message, data);
      publish();
    },
    toolResult(data) {
      finishTool(message, data);
      publish();
    },
  };
}
