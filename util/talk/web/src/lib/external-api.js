// Examples only. The settings panel never sends a generation request.
export const apiExamples = [
  { name:'대화 · 텍스트 번역', path:'chat/completions', group:'OpenAI 호환', body:{model:'sparktalk', messages:[{role:'user',content:'다음 문장을 영어로 번역해 줘. 오늘은 날씨가 맑습니다.'}]}, help:'현재 연결 모델을 사용합니다. 대화 기억과 Talk 내장 도구는 실행하지 않습니다.' },
  { name:'이미지 생성', path:'images/generations', group:'OpenAI 호환', body:{model:'sparktalk', prompt:'A quiet lighthouse at dawn', n:1, size:'1024x1024'}, help:'응답 JSON의 data[0].b64_json을 Base64 디코딩해 이미지로 저장하세요.' },
  { name:'이미지 편집', path:'images/edits', group:'OpenAI 호환', form:['image=@source.png','prompt=Change the sky to sunset','model=sparktalk'], help:'source.png를 준비하세요. multipart로 이미지를 전송하며 결과는 data[0].b64_json에 담깁니다.' },
  { name:'음성 합성', path:'audio/speech', group:'OpenAI 호환', body:{model:'sparktalk',input:'안녕하세요. 반갑습니다.',voice:'sohee',response_format:'wav'}, out:'speech.wav',help:'설정된 Qwen3 TTS 음성으로 합성합니다. wav 또는 pcm을 지정하세요.' },
  { name:'음성 인식', path:'audio/transcriptions', group:'OpenAI 호환', form:['file=@speech.wav','model=sparktalk','language=ko','response_format=json'],help:'speech.wav를 준비하세요. response_format은 json 또는 text입니다.' },
  { name:'음악 생성', path:'music/generations', body:{prompt:'Upbeat instrumental rock, electric guitar, driving drums',duration_seconds:30,seed:42},out:'music.wav',help:'ACE Music으로 1~120초 WAV를 생성합니다. 보컬곡은 lyrics와 language를 추가하세요.' },
  { name:'음악 루핑',path:'music/loops',file:'music.wav',field:'audio',body:{crossfade_ms:80},out:'loop.wav',help:'ACE Music의 48kHz 스테레오 PCM24 WAV를 준비하세요. start_seconds와 end_seconds를 생략하면 연결점을 탐색합니다.' },
  { name:'효과음 생성',path:'sfx/generations',body:{model:'stable-audio-3-medium',prompt:'A wooden door creaks open, then slams shut',duration_seconds:2.5,seed:42},out:'sfx.wav',help:'Stable Audio 3 Medium으로 44.1kHz 스테레오 PCM16 WAV를 생성합니다. prompt에 효과음을 영어로 설명하세요(1~1000자). duration_seconds는 0.1~120초(기본 3초), seed는 0~2147483647 사이의 정수(기본 42)입니다. model은 생략할 수 있습니다.' },
  { name:'영상 생성',path:'videos',body:{prompt:'Slow camera move through a sunlit forest',resolution:'480p'},out:'video.mp4',help:'MiniMax H3 텍스트 영상입니다. 480p 또는 720p를 지원하며 결과는 약 5.17초입니다.' },
  { name:'쇼츠 제작',path:'shorts/generations',body:{title:'도시의 새벽',brief:'이른 아침 도시가 깨어나는 과정을 담은 쇼츠',bgm:true,narration_enabled:true},out:'shorts.mp4',help:'기본은 30~55초 자동입니다. duration_seconds로 15~120초를 직접 지정할 수 있습니다. 내레이션과 배경음악을 각각 끌 수 있습니다. 기획·검수에는 연결 모델이 필요합니다.' },
  { name:'장문 번역',path:'documents/translations',body:{text:'The sun is rising over the mountains.',target_language:'한국어'},out:'translation.txt',help:'번역할 UTF-8 텍스트와 대상 언어를 입력하세요. 긴 글은 구간별로 처리합니다.' },
  { name:'한글 문서 번역',path:'documents/translations',file:'original.hwpx',field:'file',body:{filename:'original.hwpx',target_language:'한국어'},out:'translation.hwpx',help:'HWP 또는 HWPX 원본을 Base64로 전송합니다. 파일명과 확장자를 맞춰 주세요. 보호 문서 및 복잡한 필드는 제한될 수 있습니다.' }
];
export function apiCommand(base, item, direct=false) {
  const target = `curl -sS ${direct ? '--fail' : '--fail-with-body'} '${base}/${item.path}'`;
  if(item.form) return [target,...item.form.map(v=>`-F '${v}'`)].join(' \\\n  ');
  const data=JSON.stringify(direct ? {...item.body,stream:false} : item.body);
  const save=(direct || item.group) && item.out ? ' -o '+item.out : '';
  if(item.file) return `python3 -c 'import base64,json; d=json.loads("""${data}"""); d["${item.field}"]=base64.b64encode(open("${item.file}","rb").read()).decode(); print(json.dumps(d))' |\n  ${target} -H 'Content-Type: application/json' --data-binary @-${save}`;
  return `${target} \\\n  -H 'Content-Type: application/json' \\\n  --data '${data}'${save}`;
}
export function jobCommands(base,out) {
  return [
    ['상태 조회', 'GET', '', ''],
    ['완료 파일 저장','GET','/content', ' -o '+out],
    ['취소','POST','/cancel',''],
    ['재시도','POST','/retry','']
  ].map(([name,method,path,suffix])=>({name,command:`curl -sS --fail-with-body -X ${method} '${base}/jobs/JOB_ID${path}'${suffix}`}));
}
