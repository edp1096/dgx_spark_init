export function isGenerationTool(tool) {
  return ['video_generate', 'music_generate', 'sfx_generate', 'image_generate', 'flux2_generate', 'shorts_generate', 'shorts_manage', 'shorts_project', 'shorts_voices', 'clip_produce', 'clip_manage', 'voice_tools'].includes(tool?.name);
}

const stages = {queued:'생성 작업 대기', preparing:'생성 서비스 준비', encode:'프롬프트 인코딩', release_encoder:'인코더 메모리 정리', sample:'샘플링', release_sample_workspace:'샘플링 메모리 정리', decode_video:'영상 디코딩', release_video_vae:'디코더 메모리 정리', decode_audio:'음성 디코딩', release_audio_vae:'음성 디코더 메모리 정리', save:'생성 파일 저장', attaching:'대화에 저장', attached:'대화 저장 완료'};
const duration = seconds => { const n=Math.max(0,Math.round(seconds || 0));return `${Math.floor(n/60)}:${String(n%60).padStart(2,'0')}`; };

export function generationProgressLabel(tool) {
  const p=tool?.progress;
  if (tool?.name === 'sfx_generate' && !p) return '효과음 생성 중…';
  if (tool?.name === 'music_generate' && !p) return '음악 생성 중…';
  if (tool?.name?.startsWith('shorts_') && !p) return '쇼츠 작업 확인 중…';
  if (tool?.name?.startsWith('clip_') && !p) return '사진 영상 제작 준비 중…';
  if (tool?.name === 'voice_tools' && !p) return '음성 작업 확인 중…';
  if(!p)return tool?.name==='video_generate'?'영상 생성 준비 중…':'이미지 생성 준비 중…';
  if (p.kind === 'music' || p.kind === 'sfx') return [p.detail || (p.kind === 'sfx' ? '효과음 서비스 준비' : '음악 서비스 준비'), p.total > 0 && Number.isFinite(p.step) ? `${p.step}%` : '', `경과 ${duration(p.elapsed_seconds)}`].filter(Boolean).join(' · ');
  if (p.kind === 'voice') return [p.detail || '음성 작업 중', p.total > 0 ? `${p.step}%` : '', `경과 ${duration(p.elapsed_seconds)}`].filter(Boolean).join(' · ');
  if (p.kind === 'shorts' || p.kind === 'clip') return [p.detail || (p.kind === 'clip' ? '사진 영상 제작 중' : '쇼츠 제작 중'), p.total > 0 ? `${p.step}%` : '', `경과 ${duration(p.elapsed_seconds)}`].filter(Boolean).join(' · ');
  const stage=p.event==='idle'?'생성 파일 준비 완료':p.event==='failed'?'생성 실패':p.event==='conditioning_cache_hit'?'프롬프트 캐시 재사용':p.kind==='qwim' && p.stage==='decode_video'?'이미지 디코딩':stages[p.stage] || '생성 진행 중';
  const step=p.total>0 && p.step!==null && p.step!==undefined?` ${p.step}/${p.total}`:'';
  let eta='예상 시간 계산 중';
  if(p.eta_seconds!==null && p.eta_seconds!==undefined && p.eta_scope)eta=`${p.eta_scope==='stage'?'현재 단계':'전체'} 예상 ${duration(p.eta_seconds)} 남음`;
  if(p.event==='idle' || p.event==='failed' || p.stage==='attached')eta='';
  return [stage+step,eta,`경과 ${duration(p.elapsed_seconds)}`].filter(Boolean).join(' · ');
}
