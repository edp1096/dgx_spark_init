import assert from 'node:assert/strict';
import test from 'node:test';
import { modelCapabilities, normalizeReasoningEffort, reasoningEffortLabel, thinkingToggleValue } from './model-capabilities.js';

test('Gemma 4 exposes a boolean thinking control', () => {
  assert.deepEqual(modelCapabilities('gemma4'), {
    family: 'gemma4', reasoning: 'toggle', reasoningLevels: ['on', 'none'],
  });
});

test('Qwen 3.8 keeps typed effort levels without unsupported high', () => {
  assert.deepEqual(modelCapabilities('qwen3.8'), {
    family: 'qwen3.8', reasoning: 'effort', reasoningLevels: ['none', 'low', 'medium', 'xhigh'],
  });
});

test('FP4-Local vLLM exposes the same four Qwen effort choices', () => {
  assert.deepEqual(modelCapabilities('qwen3.8-vllm'), modelCapabilities('qwen3.8'));
  for (const level of ['none', 'low', 'medium', 'xhigh']) assert.equal(normalizeReasoningEffort('qwen3.8-vllm', level), level);
  assert.equal(normalizeReasoningEffort('qwen3.8-vllm', ''), 'medium');
  assert.equal(normalizeReasoningEffort('qwen3.8-vllm', 'max'), 'medium');
});

test('Qwen 3.8 EXL3 exposes native effort and preserves legacy on', () => {
  assert.deepEqual(modelCapabilities('qwen38fn_exl3'), {
    family: 'qwen38fn_exl3', reasoning: 'effort', reasoningLevels: ['none', 'low', 'medium', 'xhigh'],
  });
  assert.equal(normalizeReasoningEffort('qwen38fn_exl3', 'none'), 'none');
  for (const level of ['low', 'medium', 'xhigh']) assert.equal(normalizeReasoningEffort('qwen38fn_exl3', level), level);
  for (const level of ['on', 'high']) assert.equal(normalizeReasoningEffort('qwen38fn_exl3', level), 'xhigh');
  for (const level of ['off', 'false']) assert.equal(normalizeReasoningEffort('qwen38fn_exl3', level), 'none');
  for (const level of ['', 'max', 'unknown']) assert.equal(normalizeReasoningEffort('qwen38fn_exl3', level), 'medium');
  assert.equal(reasoningEffortLabel('xhigh', 'qwen38fn_exl3'), '매우 높음');
});

test('GLM-5.3 exposes compatible thinking off and native effort levels', () => {
  assert.deepEqual(modelCapabilities('glm5.3'), {
    family: 'glm5.3', reasoning: 'effort', reasoningLevels: ['off', 'low', 'high', 'max'],
  });
  assert.equal(normalizeReasoningEffort('glm5.3', 'none'), 'off');
  assert.equal(normalizeReasoningEffort('glm5.3', 'low'), 'low');
  assert.equal(normalizeReasoningEffort('glm5.3', 'high'), 'high');
  assert.equal(normalizeReasoningEffort('glm5.3', 'max'), 'max');
  assert.equal(normalizeReasoningEffort('glm5.3', 'xhigh'), 'max');
  assert.equal(reasoningEffortLabel('off'), '꺼짐');
  assert.equal(reasoningEffortLabel('high'), 'High');
  assert.equal(reasoningEffortLabel('max'), 'Max');
});

test('model names are not guessed', () => {
  assert.equal(modelCapabilities('nvidia/Gemma-4-31B-IT-NVFP4').family, 'generic');
});

test('legacy effort values map cleanly to the Gemma toggle', () => {
  assert.equal(thinkingToggleValue('low'), 'on');
  assert.equal(thinkingToggleValue('none'), 'none');
});

test('Qwen 3.8 accepts only its four supported effort values', () => {
  for (const level of ['', 'max', 'unknown']) assert.equal(normalizeReasoningEffort('qwen3.8', level), 'medium');
  for (const level of ['off', 'false']) assert.equal(normalizeReasoningEffort('qwen3.8', level), 'none');
  assert.equal(normalizeReasoningEffort('qwen3.8', 'xhigh'), 'xhigh');
  assert.equal(normalizeReasoningEffort('qwen3.8', 'high'), 'medium');
  assert.equal(normalizeReasoningEffort('qwen3.8', 'on'), 'medium');
  assert.equal(reasoningEffortLabel('none'), '꺼짐');
  assert.equal(reasoningEffortLabel('medium'), 'Medium');
});

test('DeepSeek V4 exposes its supported thinking levels', () => {
  assert.deepEqual(modelCapabilities('deepseek-v4'), {family: 'deepseek-v4', reasoning: 'effort', reasoningLevels: ['off', 'low', 'high', 'max']});
  assert.equal(normalizeReasoningEffort('deepseek-v4', 'none'), 'off');
});

test('Ornith uses Qwen3.5 thinking toggle', () => {
  assert.deepEqual(modelCapabilities('qwen3.5'), {family:'qwen3.5',reasoning:'toggle',reasoningLevels:['on','none']});
  assert.equal(normalizeReasoningEffort('qwen3.5','none'),'none');
  assert.equal(normalizeReasoningEffort('qwen3.5','high'),'on');
});

test('Gemma vLLM preserves the Gemma thinking controls', () => {
  assert.deepEqual(modelCapabilities('gemma4-vllm'),modelCapabilities('gemma4'));
  assert.equal(normalizeReasoningEffort('gemma4-vllm','high'),'on');
});

test("TensorFold retains Qwen reasoning controls", () => {
  assert.deepEqual(modelCapabilities("qwen3.8-tensorfold"), modelCapabilities("qwen3.8"));
  assert.equal(normalizeReasoningEffort("qwen3.8-tensorfold", "off"), "none");
  assert.equal(normalizeReasoningEffort("qwen3.8-tensorfold", "medium"), "medium");
});

test('Mistral 5 Nano defaults to direct responses and retains supported effort', () => {
  const levels = ['off', 'low', 'high', 'max'];
  assert.deepEqual(modelCapabilities('mistral5').reasoningLevels, levels);
  for (const value of levels) assert.equal(normalizeReasoningEffort('mistral5', value), value);
  for (const value of ['', 'none', 'medium']) assert.equal(normalizeReasoningEffort('mistral5', value), 'off');
});
