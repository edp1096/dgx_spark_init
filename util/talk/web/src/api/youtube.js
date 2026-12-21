export const youtubeLocal = typeof location !== 'undefined' && ['localhost','127.0.0.1','[::1]'].includes(location.hostname);
export const youtubeSecure = youtubeLocal || typeof location !== 'undefined' && location.protocol === 'https:';
export const youtubeRedirect = (youtubeSecure ? location.origin : 'http://localhost:8585') + '/api/youtube/callback';
export const youtubeTunnel = 'ssh -N -L 8585:127.0.0.1:8585 edp1096@' + (globalThis.location?.hostname || '');
export function reviewVideo(session,item) {
  window.dispatchEvent(new CustomEvent('youtube-review',{detail:{session,item}}));
}
export async function youtube(action,body={}) {
  const r = await fetch('/api/youtube/'+action,{method:'POST',headers:{'Content-Type':'application/json','X-Talk-YouTube':'1'},body:JSON.stringify(body)});
  if(!r.ok) throw new Error((await r.text()).trim() || 'YouTube 요청 실패');
  return r.json();
}
