// Only a failed downloader request should initiate a release lookup. A later
// successful import of the same source supersedes the earlier failure.
export function failedYtdlp403(trace) {
  const recovered = new Set();
  for (let i = (trace?.length || 0) - 1; i >= 0; i--) {
    const tool = trace[i];
    if (tool?.name !== 'media_import' || tool.running) continue;
    let url;
    try { url = JSON.parse(tool.arguments).url; } catch { /* optional source */ }
    if (url && !tool.error && tool.result) recovered.add(url);
    if (!recovered.has(url) && /yt-dlp\b/i.test(tool.error) && /\bHTTP(?: Error)?\s*403\b/i.test(tool.error)) return true;
  }
  return false;
}

const endpoints = new Map([
  ['', '/api/media/yt-dlp'],
  ['check', '/api/media/yt-dlp?check=1'],
  ['update', '/api/media/yt-dlp/update'],
  ['rollback', '/api/media/yt-dlp/rollback'],
]);

export async function requestYtdlp(action = '') {
  if (!endpoints.has(action)) throw Error('지원하지 않는 요청입니다.');
  const write = action === 'update' || action === 'rollback';
  const response = await fetch(endpoints.get(action), {
    method: write ? 'POST' : 'GET', mode: 'same-origin', redirect: 'error', cache: 'no-store',
  });
  if (!response.ok) throw Error(await response.text());
  return response.json();
}

// Called on completion only. Never walk the message history during render.
// Share the check across simultaneous turns so the media service only wakes once.
export function createYtdlpCheck(check = () => requestYtdlp('check')) {
  let pending;
  const checked = new WeakSet();
  return (run, reply) => {
    if (!reply || reply.role !== 'assistant' || checked.has(run) || run.controller?.signal.aborted ||
        !failedYtdlp403(reply.tool_trace)) return null;
    checked.add(run);
    pending ??= Promise.resolve().then(check).finally(() => { pending = null; });
    return pending;
  };
}
