# SparkTalk

로컬 AI 채팅 앱입니다. OpenAI 호환 모델에 연결하며 대화 기록은 SQLite에 저장합니다.
연결한 모델과 서비스에 따라 이미지·영상 생성, 음성 인식·답변 읽기, 문서 검색, 웹검색, SSH 작업을 사용할 수 있습니다.

번역기에서 Talk의 OpenAI 호환 API를 사용할 때는 모델명을 `sparktalk`으로 설정하세요.

## 실행

배포 바이너리 하나를 쓰기 가능한 폴더에 복사해 실행합니다.
DGX Spark는 `sparktalk-linux-arm64`, Windows PC는 `sparktalk-windows-amd64.exe`를 사용합니다.
배포본 실행에는 Go와 Node.js가 필요하지 않습니다.

```bash
chmod +x sparktalk-linux-arm64
./sparktalk-linux-arm64
```

브라우저에서 `http://서버주소:8585`에 접속합니다.
처음 실행하면 현재 폴더에 `sparktalk.yaml`과 `sparktalk.db`를 만듭니다.
첨부 파일과 지식 원문은 `sparktalk.db.media/`·`sparktalk.db.knowledge/`에 저장합니다. 백업할 때 함께 보관하세요.

DGX Spark에서 모델을 직접 실행하려면 NVIDIA 드라이버·Container Toolkit과 Docker Engine·Compose가 필요합니다.
실행 계정에 Docker 권한이 있어야 합니다. 두 Spark를 쓰는 구성은 양쪽의 SSH 연결과 Python 3·rsync도 준비합니다.

For a two-host reinstall, use the [backup and recovery guide](deploy/recovery/README.md).
Private keys and state backups remain separate from the executable and source.

## 모델과 설정

다른 세트로 전환하면 탑재된 ASR·TTS·이미지·임베딩과 허용된 공유 Extra 기능의 기본 스위치를 켭니다. 없는 기능은 꺼지며, 같은 세트에서 직접 바꾼 스위치는 저장·재시작 시 유지됩니다.

`모델 세트 중지`는 모델과 Talk가 관리하는 공유 Extra 서비스도 함께 종료합니다. 세트가 중지된 동안 Shorts 상태 조회로 작업 서비스가 자동 재기동되지 않습니다.

**쇼츠 프로젝트**에서 대화방과 별도로 소재를 검색하고 여러 편을 제작하거나 YouTube 예약 공개를 검토할 수 있습니다. [운영 및 저장 경로](docs/shorts-series.md)

쇼츠를 지원하는 모델 세트에서 새 내레이션 쇼츠를 만들면 [ACE Music](https://acemusic.ai) v1 Flash 연주곡을 기본으로 넣고 내레이션이 나올 때 음악을 낮춥니다. “배경음악 없이” 또는 “BGM 꺼”라고 요청하면 음악을 생성하지 않습니다. 장면 길이가 원본 영상보다 길면 새 컷을 추가합니다. 기본 화자는 한 명이며, 여러 명을 지정하면 장면별로 번갈아 낭독합니다. 합성 후에는 참조 음성과 장면별 화자를 대조합니다.

“바다를 주제로 내레이션 없이 자막과 음악만으로 30초 쇼츠 만들어 줘”라고 하면 음성 합성과 화자 검사를 건너뜁니다. 장면 길이와 글자 수에 맞춰 자막을 표시하고 Flash 연주곡을 넣습니다. “무음으로 자막만 넣어 줘”라고 하면 음악도 생성하지 않습니다. 수정본은 별도 요청이 없으면 이전 내레이션 설정을 유지합니다. 직접 요청할 때는 `narration_enabled`와 `bgm`을 각각 지정할 수 있습니다.

독립 음악 도구 `music_generate`의 기본값도 연주곡입니다. 보컬곡은 가사 `lyrics`와 필요에 따라 언어 `language`를 함께 지정합니다. 예를 들어 `ko`는 한국어입니다. [음악 생성 설정과 가중치 이용 조건](../../compose_yaml/ace_music/README.md)을 참고하세요.

웹 검색을 켠 상태에서 “성철스님 어록으로 쇼츠 만들어라”처럼 요청하면 원문과 발화 문맥을 확인해 인용문을 고릅니다. 출처 링크는 Talk의 영상 첨부 메시지에만 표시합니다. 영상의 제목, 자막, 내레이션에서는 출처를 생략하고 길이를 맞출 때 인용문을 유지합니다. 확인할 수 있는 자료가 없으면 제작 전에 이유를 알립니다. 발화 문맥은 모델이 판단하므로 공개 전에는 대화의 링크에서 원문을 확인할 수 있습니다.

Fish Drama 3 음성 합성과 쇼츠 내레이션은 drama-rs Q4를 사용합니다. Talk의 실행 예산은 28 GiB입니다. [GB10 비교 결과](experiments/drama3-gb10/README.md)에서 기동 시간과 메모리 실측을 확인할 수 있습니다.

FP4 Local과 TP2 세트(GLM·DeepSeek)는 Fish 음성 합성 및 ACE Music 음악 생성을 제외합니다. `disabled_support` 정책은 공유 서비스 노출, 도구 등록, 직접 생성 요청과 세트 기동에 함께 적용되며, 기존 저장 설정에도 반영됩니다. FP4의 1M 문맥·KV·프롬프트 캐시 설정은 유지합니다.

1. **설정 → 시스템 → 모델 준비**에서 사용할 모델을 선택하고 **전체 준비**를 실행합니다.
2. 준비가 끝나면 상단 모델 메뉴에서 세트를 선택해 시작합니다.
3. Extra Media·Collector·Documents·SSH는 **설정 → 시스템 → 지원 서비스**에서 준비합니다.

모델 준비는 필요한 이미지 빌드·가중치 다운로드·변환을 수행하고, 준비된 파일은 재사용합니다.
접근 제한 모델은 Hugging Face 이용 조건에 동의한 뒤 모델 준비 화면에 토큰을 등록합니다.
외부 모델 서버를 연결하거나 세트·실행 호스트를 바꾸려면 [AI 세트 설정](examples/README.md)을 참고하세요.

Qwen 3.8 Flash-Next EXL3는 `ghcr.io/edp1096/tsfold-qwen38fn-exl3:db281878-tune1-xgr028-video1` 이미지 하나로 실행합니다.
최초 설치 시 비공개 GHCR 패키지 읽기 권한이 필요합니다. 이미지에는 TensorFold와 비전 처리 코드가 포함되며 가중치와 런타임 캐시만 마운트합니다.
EXL3 이미지는 빌드 단계에서 영상 한도를 파일당 128 MiB, 합산 160 MiB, HTTP 요청 전체 256 MiB로 설정합니다. Talk는 가장 최근 영상 하나를 보내며 영상당 최대 256장까지 서버가 샘플링합니다. 서버가 상향된 한도를 알리지 않으면 16 MiB 초과 영상은 대표 프레임 8장으로 전달합니다.
[2.68bpw 검증 절차](experiments/qwen38-sc268/README.md)를 참고하세요.

`Qwen 3.8 Flash-Next FP4-Local`은 로컬에서 제작한 Huihui v2 체크포인트를 사용합니다.
[Compose 구성과 준비 조건](../../compose_yaml/qwen38_fn_fp4_local_tsfold/README.md)을 참고하세요.

Qwen FP4-Local과 EXL3는 Talk에 내장된 Compose 설정과 빌드 파일을 사용합니다. `compose_yaml` 아래의 독립 실행용 파일은 앱에 복사하지 않으며 실행 중에도 읽지 않습니다.

Qwen EXL3는 기본 3.05bpw 외에 **2.68bpw · NG6 · Ablit 1.0**을 지원합니다. **설정 → 시스템 → AI 세트 → Qwen EXL3 → 실행·포트 상세 설정**에서 MTP 2.5비트 또는 4비트를 고를 수 있습니다. 기존 NG6 파일을 재사용하며 4비트 선택 시 기존 3.05bpw의 마지막 파일에서 MTP 텐서만 읽습니다. [실측 결과](docs/qwen38-sc268.md)와 [검증 방법](experiments/qwen38-sc268/README.md)을 참고하세요.

GB10에서 2.68bpw와 MTP 2.5비트를 함께 선택하면 긴 입력에 32행 EXL3 커널과 NG6 병렬 조회를 사용합니다. 도구를 호출한 뒤에는 같은 입력 앞부분을 재사용합니다. [프리필 실측과 적용 범위](docs/qwen38-prefill.md)에서 확인할 수 있습니다. [FP4 Local과 2.68bpw 응답 시간 비교](docs/qwen38-fp4-vs-sc268.md)에서는 첫 글자와 전체 완료 시간을 따로 측정했습니다.

- **라이브러리**: 기억·문서 지식·스킬·작업 절차를 관리합니다.
- **도구 메뉴**: 웹검색·음성대기·대화별 SSH 허용을 설정합니다.
- **설정 → 음성 → 답변 음성**: 언어·화자·자동 읽기·속도를 설정합니다. 속도는 기본 `1.0`이며 `1.2~1.3`으로 올릴 수 있습니다.

마이크는 HTTPS 또는 localhost에서 사용할 수 있습니다. HTTP 접속 설정은 앱의 **마이크 사용 방법**을 참고하세요.

## EPUB 문서 번역

`.epub` 파일을 첨부하고 전체 번역을 요청할 수 있습니다. 첨부 미리보기·지식 가져오기·전체 문서 번역은 같은 EPUB 파서를 사용하며, EPUB 2/3의 OPF 읽기 순서에 따라 XHTML/HTML 본문과 각주·부록을 읽습니다. 지원하지 않는 본문 형식은 manifest에 지정된 XHTML/SVG 대체 본문을 사용합니다.

제목·저자·언어, 문단·표·링크·일반 이미지를 유지합니다. SVG 본문과 삽화는 텍스트와 포함된 이미지를 번역 원문으로 읽으며, 벡터 도형과 원래 배치는 유지하지 않습니다. 암호화된 본문은 오류로 알리며, 글꼴만 난독화된 책은 본문을 읽을 수 있습니다. 이미지에만 들어 있는 글자는 OCR하지 않습니다.

원본 32MiB·압축 해제 총량 128MiB·본문 400만 자 제한이 적용됩니다. 결과는 기존 TXT/Markdown/HTML/ZIP 및 문서 변환 기능으로 받으며, EPUB 파일로 내보내기는 지원하지 않습니다.

## 외부 툴 공통 API

설정 → 시스템 → 시작·연결의 **외부 툴 연결**에서 공통 API 주소를 복사합니다.
Base URL은 `http://서버주소:8585/v1`, 고정 모델 ID는 `sparktalk`입니다.
모델 세트를 전환하면 새 요청은 새 활성 모델로 전달됩니다. 진행 중인 요청은 기존 대상에 유지되며, 모델 서버를 중지하면 해당 요청이 종료될 수 있습니다.

`GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/responses`를 제공합니다.
생성 요청의 도구 정의·멀티모달 입력·스트리밍과 서버 오류는 그대로 전달하며, Responses API를 포함한 기능 지원 여부는 모델 서버에 따릅니다. Talk의 기억·내장 도구 실행 루프는 사용하지 않습니다.
공통 API에 별도 키는 필요하지 않으며, 클라이언트가 키 입력을 요구하면 임의 값을 사용합니다. 업스트림 인증에는 Talk에 저장된 모델 API 키를 사용합니다.
`GET /api/model-api`는 공통 경로와 현재 모델 ID, API 추론 기본값을 반환합니다.

### 대화방 없이 부가기능 호출

**외부 툴 연결 → API 사용법 · 호출 예시**에서 기능별 curl 명령을 복사할 수 있습니다. 서버에 접근하는 누구나 키 없이 연산을 요청할 수 있으므로 신뢰하는 네트워크에서 사용하세요.

- OpenAI 요청 형식 일부를 지원합니다. `POST /v1/images/generations`와 `/v1/images/edits`는 이미지 한 장을 Base64로 반환합니다. `/v1/audio/speech`는 설정된 음성으로 PCM 또는 WAV를, `/v1/audio/transcriptions`는 JSON 또는 텍스트를 반환합니다.
- SparkTalk 확장 경로는 `POST /v1/music/generations`, `/v1/music/loops`, `/v1/sfx/generations`, `/v1/videos`, `/v1/shorts/generations`, `/v1/documents/translations`입니다. 필요한 지원 서비스를 활성화하세요. 번역과 쇼츠 기획에는 연결된 언어 모델이 필요합니다.
- `qwen38fn_exl3` 세트의 Stable Audio 3 Medium SFX(`extra-sfx`, 포트 8731)는 `POST /v1/sfx/generations`로 44.1kHz 스테레오 PCM16 WAV를 생성합니다. `prompt`에 원하는 효과음을 영어로 설명하세요(1~1000자). `duration_seconds`는 0.1~120초(소수 허용, 기본 3초), `seed`는 0~2147483647 사이의 정수(기본 42)이며 `model`은 생략하거나 `stable-audio-3-medium`으로 지정합니다.
- 확장 요청에 `"stream":false`를 넣으면 작업 완료 후 HTTP 200으로 파일을 한 번에 반환합니다. 연결 종료 시 취소를 요청하며 별도 다운로드 링크는 남기지 않습니다. 실시간 스트리밍은 지원하지 않습니다.
- `stream`을 생략한 확장 요청은 HTTP 202와 작업 ID를 반환합니다. `GET /v1/jobs/{id}`로 단계와 진행률, 추정 가능한 경우 남은 초를 확인합니다. 완료 후 `GET /v1/jobs/{id}/content`로 저장합니다. `POST /v1/jobs/{id}/cancel`로 취소하거나 실패·취소 후 `POST /v1/jobs/{id}/retry`로 새 작업을 시작합니다.
- 확장 작업은 접수 순서대로 하나씩 실행하며 최대 8개가 대기합니다. ID를 아는 사람은 결과를 내려받을 수 있습니다. 외부 API 작업과 다운로드 링크는 종료 1시간 후 또는 서버 재시작 시 만료됩니다.

### 외부 요청 추론 설정

Chat Completions는 `"reasoning_effort":"low"`, Responses는 `"reasoning":{"effort":"low"}` 형식을 사용합니다.
설정의 **추론 기본값 → 외부 요청 추론 기본값 (/v1)** 에서 생략 시 적용할 값을 선택합니다.
초깃값은 꺼짐입니다. 런타임 기본값을 선택하면 생략된 요청에 추론 필드를 추가하지 않습니다.
대화창 설정과 독립적이며, 일반 호환 모델(generic)과 `/v1/completions`는 변환하지 않습니다.

| 요청 | Gemma 4 추론 토큰 상한 | Qwen 3.8 | DeepSeek V4 · Mistral 5 · GLM 5.3 |
| --- | ---: | --- | --- |
| none, off | 꺼짐 | 꺼짐 | 꺼짐 |
| minimal | 64 | low | low |
| low | 128 | low | low |
| medium, on | 256 | medium | high |
| high | 512 | xhigh | high |
| xhigh | 1024 | xhigh | max |
| max | 2048 | xhigh | max |

Gemma 예산은 Talk의 변환 기준입니다. 요청의 총 출력 한도가 있으면 자동 예산을 그 절반 이하로 줄입니다.
종료 토큰 등으로 실제 집계가 조금 달라질 수 있으며, 총 한도가 작으면 답변이 잘릴 수 있습니다.
SGLang의 `custom_params.thinking_budget` 또는 vLLM의 `thinking_token_budget`을 직접 지정하면 해당 예산을 유지합니다.
`chat_template_kwargs.enable_thinking` 등 전용 추론 모드를 지정하면 공통 단계보다 우선하며 자동 예산을 추가하지 않습니다.
Responses는 해당 경로를 제공하는 런타임에서만 사용할 수 있습니다.

## 개발·빌드

[주요 개선 과제 · 공통 도구·지시문 동적 선별](docs/tool-selection-plan.md) · [진행 메모](../../memos/SPARKTALK_TOOL_SELECTION.md)

`util/talk`에서 실행합니다. Go 1.25+와 Node.js 20.19.x 또는 22.12+가 필요합니다.

```bash
make build   # 프런트엔드·백엔드 빌드
make dist    # dist/에 Linux·Windows, amd64·arm64 배포본 생성
make test    # 테스트
```

개발 서버는 두 터미널에서 실행합니다.

```bash
go run ./cmd/chat
```

```bash
cd web
npm install
npm run dev
```

개발 화면은 `http://127.0.0.1:5173`입니다.
DGX Spark 자동기동용 [systemd 서비스](deploy/systemd/sparktalk.service)는 실제 설치 경로에 맞춰 사용합니다.

GLM 5.3 Flash FP4-Local uses the independently packaged `recipe_sources/glm53-fp4` runtime: two Sparks, vLLM/B12X, FP8 KV, 1M context, MTP 5 and Huihui abliterated weights by default. MTP 1 is selectable for Korean decode. Talk never reads `compose_yaml` at runtime. The standalone recipe and comparison evidence are archived in [glm53f_fp4_local_vllm](../../compose_yaml/zzz_not_use/glm53f_fp4_local_vllm/README.md).

Source: the active recipe's pinned model/runtime references and local qualification records.
