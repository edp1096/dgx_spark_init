import assert from 'node:assert/strict';
import test from 'node:test';
import { applyExternalModelType, normalizePublicSettings } from './settings.js';

test('normalizes partial public settings without duplicating backend defaults', () => {
  const settings = normalizePublicSettings({ model: {}, appearance: { theme: 'unknown' } });
  assert.deepEqual(settings.model.system_prompt_presets, []);
  assert.equal(settings.image.endpoint, 'http://127.0.0.1:8691');
  assert.equal(settings.image.mode, 'basic');
  assert.equal(settings.model.system_prompt_preset, '');
  assert.equal(settings.appearance.theme, 'system');
  assert.deepEqual(settings.tts, { speak_rate: 1, hanja_reading: 'korean', omit_parentheticals: true });
  assert.deepEqual(settings.memory, { always_max_results: 6, always_token_budget: 1024, max_results: 5, token_budget: 2048 });
  for (const section of ['server', 'context', 'asr', 'tools']) {
    assert.deepEqual(settings[section], {});
  }
  assert.deepEqual(settings.extra, { collector_enabled: true, documents_enabled: false, documents_endpoint: 'http://127.0.0.1:8696' });
});

test('preserves Japanese automatic Hanja reading', () => {
  const settings = normalizePublicSettings({ tts: { hanja_reading: 'japanese', omit_parentheticals: false } });
  assert.equal(settings.tts.hanja_reading, 'japanese');
  assert.equal(settings.tts.omit_parentheticals, false);
});

test('selecting GLM and switching away preserves auxiliary service settings', () => {
 for (const enabled of [true, false]) {
  const settings = normalizePublicSettings({
    model: { endpoint: 'http://192.168.100.61:8000', default_model: 'old', reasoning_effort: 'low' },
    context: { window_tokens: 32768 },
    asr: { enabled: true },
    tts: { enabled: true },
    tools: { media_import_enabled: true },
    image: { enabled: true },
    extra: { ssh_enabled: true, collector_enabled: true },
  });
  settings.asr.enabled = enabled;
  settings.tts.enabled = enabled;
  settings.image.enabled = enabled;
  settings.extra.ssh_enabled = enabled;
  settings.extra.collector_enabled = enabled;
  settings.tools.media_import_enabled = enabled;
  const auxiliary = structuredClone({ asr: settings.asr, tts: settings.tts, image: settings.image, extra: settings.extra, tools: settings.tools });
  applyExternalModelType(settings, 'glm5.3');
  assert.equal(settings.model.endpoint, 'http://192.168.100.61:8000');
  assert.equal(settings.model.default_model, 'glm-5.3-flash');
  assert.equal(settings.model.model_type, 'glm5.3');
  assert.equal(settings.model.reasoning_effort, 'max');
  assert.equal(settings.context.window_tokens, 524288);
  for (const [section, expected] of Object.entries(auxiliary)) assert.deepEqual(settings[section], expected);
  applyExternalModelType(settings, 'qwen3.8');
  for (const [section, expected] of Object.entries(auxiliary)) assert.deepEqual(settings[section], expected);
 }
});

test('selecting another external model type changes only the request profile', () => {
  const settings = normalizePublicSettings({ model: { default_model: 'custom' } });
  applyExternalModelType(settings, 'generic');
  assert.equal(settings.model.model_type, 'generic');
  assert.equal(settings.model.default_model, 'custom');
});

test('DeepSeek sampling settings persist across model changes and default to neutral', () => {
  const settings = normalizePublicSettings({ model: {} });
  assert.deepEqual(settings.model.deepseek_penalties, { mode: 'off', repetition_penalty: 1, frequency_penalty: 0 });
  const custom = { mode: 'retry', repetition_penalty: 1.03, frequency_penalty: 0.08 };
  settings.model.deepseek_penalties = { ...custom };
  applyExternalModelType(settings, 'glm5.3');
  applyExternalModelType(settings, 'deepseek-v4');
  assert.deepEqual(normalizePublicSettings(settings).model.deepseek_penalties, custom);
});
