const GENERIC_REASONING_LEVELS = ['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'];
const QWEN_REASONING_LEVELS = ['none', 'low', 'medium', 'xhigh'];
const GLM53_REASONING_LEVELS = ['off', 'low', 'high', 'max'];
const THINKING_OFF_VALUES = new Set(['', '0', '0.0', 'none', 'off', 'false', 'no_think', 'disabled']);

export function modelCapabilities(modelType) {
  const inputType = String(modelType || '').trim().toLowerCase();
  const type = inputType === 'qwen3.8-exl3' ? 'qwen38fn_exl3' : ['qwen3.8-vllm', 'qwen3.8-tensorfold'].includes(inputType) ? 'qwen3.8' : inputType;
  if (type === 'gemma4' || type === 'gemma4-vllm' || type === 'qwen3.5') {
    return { family: type === 'gemma4-vllm' ? 'gemma4' : type, reasoning: 'toggle', reasoningLevels: ['on', 'none'] };
  }
  if (type === 'qwen3.8' || type === 'qwen38fn_exl3') {
    return { family: type, reasoning: 'effort', reasoningLevels: QWEN_REASONING_LEVELS };
  }
  if (type === 'mistral5' || type === 'glm5.3' || type === 'deepseek-v4') {
    return { family: type, reasoning: 'effort', reasoningLevels: GLM53_REASONING_LEVELS };
  }
  return { family: 'generic', reasoning: 'effort', reasoningLevels: GENERIC_REASONING_LEVELS };
}

export function thinkingToggleValue(value) {
  return THINKING_OFF_VALUES.has(String(value || '').trim().toLowerCase()) ? 'none' : 'on';
}

export function normalizeReasoningEffort(modelType, value) {
  const profile = modelCapabilities(modelType);
  const normalized = String(value || '').trim().toLowerCase();
  if (profile.family === 'qwen38fn_exl3') {
    if (!normalized) return 'medium';
    if (THINKING_OFF_VALUES.has(normalized)) return 'none';
    if (normalized === 'on' || normalized === 'high') return 'xhigh';
    return profile.reasoningLevels.includes(normalized) ? normalized : 'medium';
  }
  if (profile.family === 'qwen3.8') {
    if (!normalized) return 'medium';
    if (THINKING_OFF_VALUES.has(normalized)) return 'none';
    if (normalized === 'on' || normalized === 'high') return 'medium';
    return profile.reasoningLevels.includes(normalized) ? normalized : 'medium';
  }
  if (profile.family === 'mistral5') return profile.reasoningLevels.includes(normalized) ? normalized : 'off';
  if (profile.family === 'glm5.3' || profile.family === 'deepseek-v4') {
    if (THINKING_OFF_VALUES.has(normalized)) return 'off';
    return profile.reasoningLevels.includes(normalized) ? normalized : 'max';
  }
  if (profile.reasoning === 'toggle') return thinkingToggleValue(normalized);
  return String(value || '').trim();
}

export function reasoningEffortLabel(value, modelType) {
  if (modelCapabilities(modelType).family === 'qwen38fn_exl3') {
    return { none: '꺼짐', low: '낮음', medium: '중간', xhigh: '매우 높음' }[value] || String(value || '');
  }
  switch (value) {
    case 'off':
    case 'none': return '꺼짐';
    case 'low': return 'Low';
    case 'high': return 'High';
    case 'xhigh': return 'XHigh';
    case 'max': return 'Max';
    case 'medium': return 'Medium';
    default: return String(value || '');
  }
}
