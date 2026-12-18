import assert from 'node:assert/strict';
import test from 'node:test';
import { normalizeAvailableModels, resolveAvailableModel, restoreSessionSelection } from './model-selection.js';

test('uses the current runtime model when a conversation model is stale', () => {
  const current = 'qwen-current';
  assert.equal(resolveAvailableModel([current], 'gemma-previous', current), current);
});

test('keeps a conversation model while it remains available', () => {
  assert.equal(resolveAvailableModel(['model-a', 'model-b'], 'model-b', 'model-a'), 'model-b');
});

test('retains the remembered model while the model API is unavailable', () => {
  assert.equal(resolveAvailableModel([], 'remembered-model', 'configured-model'), 'remembered-model');
});

test('normalizes duplicate and blank model entries', () => {
  assert.deepEqual(normalizeAvailableModels([' model-a ', '', 'model-a', null, 'model-b']), ['model-a', 'model-b']);
});

test('a late session load keeps a newer selection and ignores a stale model effort', () => {
  const model = 'qwen38fn_exl3';
  const baseline = {model, effort:'medium'};
  const options = {modelType:'qwen3.8-tensorfold', models:[model], settings:{model:{default_model:model}}, session:{model,reasoning_effort:'low'}, baseline, current:baseline};
  assert.deepEqual(restoreSessionSelection(options), {model,effort:'low'});
  assert.deepEqual(restoreSessionSelection({...options,session:{model:'old-model',reasoning_effort:'off'}}), baseline);
  for (const current of [{model,effort:'xhigh'}, {model:'another',effort:'medium'}]) {
    assert.deepEqual(restoreSessionSelection({...options,current}), current);
  }
});
