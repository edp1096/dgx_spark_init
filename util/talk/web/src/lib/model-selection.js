import { normalizeReasoningEffort } from './model-capabilities.js';

export function normalizeAvailableModels(models) {
  if (!Array.isArray(models)) return [];
  return [...new Set(models
    .filter((model) => typeof model === 'string')
    .map((model) => model.trim())
    .filter(Boolean))];
}

// A session remembers the model that produced its previous replies, but that
// historical value must not become a selectable model after the runtime has
// switched to a different engine.
export function resolveAvailableModel(models, preferred = '', fallback = '') {
  const available = normalizeAvailableModels(models);
  if (!available.length) return preferred || fallback || '';
  if (preferred && available.includes(preferred)) return preferred;
  if (fallback && available.includes(fallback)) return fallback;
  return available[0];
}

// Completing an asynchronous history load must not undo a newer model or
// effort selection.
export function restoreSessionSelection({ models, session, settings, modelType, current, baseline }) {
  if (current.model !== baseline.model || current.effort !== baseline.effort) return current;
  const model = resolveAvailableModel(models, session?.model, settings?.model?.default_model || current.model);
  const saved = session?.model === model ? session?.reasoning_effort : undefined;
  return { model, effort: saved ? normalizeReasoningEffort(modelType, saved) : current.effort };
}
