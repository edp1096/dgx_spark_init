# SparkTalk Extra

SparkTalk의 부가기능 서비스 모음이다. 기존 Go 서비스와 문서 생성 서비스 DocMS를
한 Makefile에서 관리하며 서비스별 컨테이너로 실행한다.

| 서비스 | 컨테이너 | 기본 주소 | 역할 |
|---|---|---|---|
| Collector | `sparktalk-extra-collector` | `127.0.0.1:8695` | 공개 URL의 HTML·표·문서 수집과 필요 시 Chromium 렌더링 |
| Media | `sparktalk-extra-media` | `127.0.0.1:8690` | FFmpeg, yt-dlp, Deno를 이용한 미디어 취득·변환 |
| SSH | `sparktalk-extra-ssh` | `127.0.0.1:8699` | 등록 서버 연결 확인, 호스트 키 검증, 승인된 명령 실행 |
| DocMS | `sparktalk-extra-documents` | `127.0.0.1:8696` | DOCX·PPTX·XLSX·PDF 생성과 수식 계산 |
| Embedding | `sparktalk-embedding` | `127.0.0.1:8701` | EmbeddingGemma 2 의미 검색과 BGE 도구 선별 |
| Shorts | `sparktalk-extra-shorts` | `127.0.0.1:8725` | 쇼츠 제작 |
| Fish Drama3 | `sparktalk-fish-drama3` | `127.0.0.1:8726` | 음성 합성 |
| ACE Music V1 Flash | `sparktalk-music-ace` | `127.0.0.1:8727` | 음악 생성 |

Cloudflare 통과나 브라우저 자동화가 필요한 미디어 사이트는 별도의
`media_access_api`가 담당한다.

## 쇼츠·음성·음악 설치

GHCR의 `ghcr.io/edp1096/dgx_spark_init/` 아래에 ARM64 이미지 `extra-shorts:0.4.19`, `extra-fish:0.5.0`, `extra-music-ace:1.1.1`을 배포한다.
Talk는 로컬에 해당 버전이 없으면 먼저 다운로드하고, 실패하면 내장 소스로 빌드한다.
독립 Compose에서는 `docker compose pull shorts fish music-ace`로 미리 받을 수 있다.
비공개 패키지에는 GHCR 읽기 권한이 필요하다.

Fish와 ACE Music의 생성 모델은 외부 캐시에서 읽는다. Shorts에는 음성 구간 검출용 Silero VAD가 포함된다.

## 임베딩과 도구 선별

이미지는 `ghcr.io/edp1096/dgx_spark_init/extra-embedding:0.2.0`이다.
Talk는 로컬 이미지가 없으면 GHCR에서 받고, 가져오지 못하면 내장 소스로 빌드한다.
한 컨테이너에서 `/v1/encode`와 `/rerank`를 제공한다. 가중치는 이미지에 포함하지 않는다.
기본 캐시 경로는 `~/.cache/huggingface/google/embeddinggemma-2`와
`~/.cache/huggingface/BAAI/bge-reranker-v2-m3`이다. 독립 Compose 사용 시 두 경로에 각각 모델 파일을 준비한다.
`SPARKTALK_HF_CACHE`로 캐시 루트를 지정할 수 있다. `/health`의 `ready`는 첫 인코딩 이후,
`reranker_ready`는 BGE 초기화 이후 활성화된다.

Talk는 DeepSeek TP2 프리셋에서 워커의 사설 주소를 사용하고 나머지 기본 프리셋은 로컬에서 실행한다.
인증이 없는 내부 API이므로 신뢰할 수 있는 장비 사이에서만 8701 포트를 허용한다.
도구 선별 시 Talk가 후보별 임베딩 유사도와 BGE 점수를 각각 표준화한 뒤 75 대 25로 합산한다.
시간 초과나 BGE 응답 오류가 발생하면 기존 선별 경로를 사용한다.

## 실행

```bash
cd compose_yaml/sparktalk_extra
make test
make up
make ps
```

```bash
make logs
make collector-logs
make media-logs
make ssh-logs
make down
make clean
```

`make clean`과 `make purge`는 저장소 밖의 SSH 키·known_hosts를 삭제하지 않는다.
기본 SSH 데이터 위치는 다음과 같다.

```text
$HOME/.local/share/sparktalk/extra/ssh/
├── keys/
└── state/
    └── known_hosts
```

다른 위치는 `SSH_DATA_DIR=/path make up`으로 지정한다.

공통 Compose에서 `make build`는 소스 빌드가 필요할 때만 사용한다. Documents만 별도로
실행하는 기존 `make docms-build`, `make docms-up`, `make docms-down`, `make docms-ps`,
`make docms-logs`도 유지한다. 두 Compose 경로를 동시에 실행하지 않는다. 기동 후
`make docms-test`로 샘플을 검증한다. [DocMS 안내](docms/README.md).

## SSH 키

SSH는 **공개키 인증만 지원**한다. 서버 계정 비밀번호 인증과 암호화된 개인키의
passphrase 입력은 지원하지 않는다. 키 방식에서는 다음 두 파일이 한 쌍이다.

- 개인키: SparkTalk Extra만 보관하며 외부로 보내지 않는 파일
- 공개키: 접속할 서버의 `~/.ssh/authorized_keys`에 등록하는 파일

`키 ID`는 암호가 아니라 Extra가 사용할 개인키 파일의 별명이다. 영문·숫자와
마침표·밑줄·하이픈을 사용할 수 있으며, 예를 들어 `dgx-main`처럼 정한다.

### DGX Spark 자기 자신에 접속하는 예

가장 간단한 방법은 SparkTalk 웹의 **설정 → SparkTalk Extra → 인증 키**에서
키 ID `dgx-main`을 입력하고 **Ed25519 생성**을 누르는 것이다. 개인키는 Extra가
외부 키 폴더에 직접 생성하므로 브라우저로 전송되거나 컨테이너 이미지에 포함되지
않는다. 화면에 나타난 공개키는 **공개키 복사**로 복사한다.

복사한 한 줄을 접속 대상 계정의 `~/.ssh/authorized_keys`에 추가한다. DGX Spark
자기 자신이라면 터미널에서 다음처럼 등록한다.

```bash
mkdir -p /home/edp1096/.ssh
chmod 700 /home/edp1096/.ssh
printf '%s\n' '화면에서 복사한 ssh-ed25519 공개키 한 줄' \
  >> /home/edp1096/.ssh/authorized_keys
chmod 600 /home/edp1096/.ssh/authorized_keys
```

기존 개인키를 가져오려면 인증 키 영역에서 동일한 키 ID와 파일을 선택한다.
개인키가 평문 네트워크를 지나지 않도록 **HTTPS 또는 localhost로 접속한 웹에서만**
업로드가 활성화된다. 원격 HTTP 접속에서는 서버 내부 Ed25519 생성만 사용할 수 있다.

CLI 등록도 계속 지원한다. 현재 계정에 키가 없다면 passphrase 없는 SparkTalk
전용 키를 만든다.

```bash
mkdir -p /home/edp1096/.ssh
chmod 700 /home/edp1096/.ssh
ssh-keygen -t ed25519 \
  -f /home/edp1096/.ssh/sparktalk_ed25519 \
  -N ""
```

생성된 공개키를 DGX Spark의 로그인 허용 목록에 추가한다.

```bash
cat /home/edp1096/.ssh/sparktalk_ed25519.pub \
  >> /home/edp1096/.ssh/authorized_keys
chmod 600 /home/edp1096/.ssh/authorized_keys
```

개인키를 Extra의 저장소 밖 전용 디렉터리로 가져온다.

```bash
cd /home/edp1096/workspace/dgx_spark_init/compose_yaml/sparktalk_extra
make ssh-key-import \
  SSH_KEY=/home/edp1096/.ssh/sparktalk_ed25519 \
  SSH_KEY_ID=dgx-main
```

SparkTalk 웹의 **설정 → SparkTalk Extra → 서버 추가**에는 다음처럼 입력한다.

```text
표시 이름: DGX Spark
별칭: dgx-main
호스트: 192.168.100.61
포트: 22
사용자: edp1096
키 ID: dgx-main
제한시간(초): 60
```

다른 서버에 접속할 때는 화면에서 복사한 공개키(또는 CLI에서 만든
`sparktalk_ed25519.pub`)를 그 서버 계정의 `~/.ssh/authorized_keys`에 등록하고
화면의 호스트·사용자만 해당 서버에 맞춘다.
`ssh-copy-id`를 이용하면 최초 등록 과정에서만 원격 서버 비밀번호를 요구할 수
있지만, 이후 SparkTalk의 실제 접속에는 비밀번호가 사용되지 않는다.

호스트 주소·사용자·키 ID 같은 프로필은 SparkTalk의 SQLite에 저장한다. 저장 후
`시험`을 누르면 처음 연결할 때 SHA256 호스트 지문이 표시된다. 대상 서버에서
다음 명령으로 제공 중인 모든 호스트 공개키 지문을 확인하고, 화면의 SHA256 값과
일치하는 항목이 있을 때만 `이 키 신뢰`를 누른다. Ed25519만 고정해서 확인하면
서버가 ECDSA 키를 제시하는 경우 엉뚱한 지문과 비교하게 된다.

```bash
for key in /etc/ssh/ssh_host_*_key.pub; do
  ssh-keygen -lf "$key"
done
```

신뢰한 호스트 키는 Extra의 `known_hosts`에 기록된다. 이후 서버 키가 달라지면
자동으로 덮어쓰거나 신뢰하지 않고 연결을 차단한다.

설정에서 미리 `시험`하지 않고 채팅에서 첫 명령을 실행해도 된다. 이 경우 독립된
명령 승인 카드에 새 호스트의 SHA256 지문과 `키 신뢰 후 이번만`, `키 신뢰·대화
허용` 버튼이 함께 나타난다. 승인하면 Extra가 접속 직전에 같은 키인지 다시
확인한 뒤 `known_hosts`에 기록하고 명령을 실행한다. 이미 신뢰한 키가 나중에
바뀐 경우에는 이 버튼을 제공하지 않고 연결을 차단한다.

UI에서 생성하거나 import한 개인키도 저장소·YAML·SQLite·컨테이너 이미지에 넣지
않으며, 호스트의 다음 위치에 0600 권한으로 보관된다. SSH 컨테이너는 이 외부
폴더만 마운트해서 사용하므로 컨테이너 재빌드 후에도 유지된다.

```text
$HOME/.local/share/sparktalk/extra/ssh/keys/dgx-main
```

SSH API는 비밀번호, 암호화된 개인키, 대화형 PTY를 지원하지 않는다. 명령은
SparkTalk 화면에서 기본적으로 개별 승인하며 stdout/stderr, 종료 코드와 소요
시간이 읽기 전용 도구 기록으로 남는다.

명령 승인에서 `이번만 실행`을 선택하면 다음 명령도 다시 묻는다. `이 대화에서
허용`을 선택하면 현재 대화방과 해당 서버에 한해 이후 명령을 자동 승인한다. 이
허용 관계는 SparkTalk SQLite에 대화 ID와 서버 프로필 ID만 저장되므로 앱을
재시작해도 유지된다. 채팅 상단의 **SSH 허용** 메뉴에서 서버별 또는 전체 해제가
가능하며, 서버 프로필 변경·삭제 또는 대화방 삭제 시 자동 해제된다. 다른 대화방과
다른 서버에는 적용되지 않으며 명령, 개인키, 비밀번호는 이 권한 레코드에 저장하지
않는다.

## Collector API

`auto`는 먼저 일반 HTTP로 원문을 가져오고, HTML 본문이 거의 없는 JavaScript
셸일 때만 Chromium으로 다시 렌더링한다. `direct`와 `browser`로 방식을 고정할
수도 있다. 결과 ZIP에는 `manifest.json`, 원문, 정규화 텍스트, 표·링크·네트워크 자원 JSON과
브라우저 방식의 화면 캡처가 들어간다. HTML 표는 행과 열 경계를 유지한 텍스트와
구조화 JSON을 함께 생성한다.

전자책 처리는 Collector 내부의 `publicationAdapter` 레지스트리로 분리한다. 어댑터는
출판사 도메인이 아니라 뷰어 엔진의 설정·자원 구조를 감지하고, 페이지 번호·원문 URL로
구성된 `normalized/publication.json`을 만든다. 첫 어댑터인 `cbs-ibook`은 CBS iBook 호환
뷰어의 `config.js`를 읽어 공개 PDF 페이지 계획을 만든다. 새 뷰어는 공통 수집·보안·ZIP
규격을 수정하지 않고 어댑터 하나만 추가한다. 미지원 뷰어도 화면 캡처와
`normalized/resources.json`이 남으므로 새 어댑터 분석 자료로 사용할 수 있다.

Collector는 URL 한 건을 읽어 ZIP으로 돌려주는 무상태 서비스다. 전자책 전체를
순회하거나 작업 이력·재시도·원문 보존 상태를 컨테이너 안에 저장하지 않는다.
페이지 계획을 받은 SparkTalk이 SQLite 작업을 만들고 각 쪽을 다시 요청하므로,
중지·재개·실패 재시도와 저장 파일 정리가 앱 데이터의 수명 주기를 따른다.

```bash
curl http://127.0.0.1:8695/health

curl -H 'Content-Type: application/json' \
  -d '{"url":"https://example.com","mode":"auto"}' \
  http://127.0.0.1:8695/v1/collect -o collected.zip
```

직접 요청·리다이렉트·브라우저 하위 요청 모두에서 루프백, 사설망, 링크 로컬
주소를 차단한다. 로그인·DRM·사람 확인을 우회하지 않으며 쿠키와 인증 헤더를
영구 저장하지 않는다. Chromium 프로필은 요청별 임시 폴더에서 실행 후 삭제한다.

## Media API

컨테이너 내부 API는 8698을 유지하고, 호스트에서는 SeedVR2의 8698과 충돌하지
않도록 8690으로 공개한다.

```bash
curl http://127.0.0.1:8690/health

curl --data-binary @input.mp4 -H 'Content-Type: video/mp4' \
  http://127.0.0.1:8690/v1/probe

curl -F file=@input.mp4 \
  'http://127.0.0.1:8690/v1/audio/extract?sample_rate=16000&channels=1' \
  -o audio.wav

curl -H 'Content-Type: application/json' \
  -d '{"url":"https://www.youtube.com/watch?v=VIDEO_ID","max_download_mb":64,"max_height":720}' \
  http://127.0.0.1:8690/v1/source/download -o media.mp4
```

모델 영상 디코더와의 호환성을 위해 URL 영상은 용량 한도 안에서 H.264
30fps 이하 포맷을 우선한다. 적합한 스트림이 없으면
H.264/yuv420p/AAC MP4로 자동 정규화한다. AV1·VP9·고프레임률
영상에서 발생하는 SGLang/Decord 디코더 오류를 피하기 위한 처리다.

대용량 다운로드·변환 임시 파일은 RAM 기반 `/tmp`가 아니라 컨테이너의
`/var/tmp/sparktalk-extra-media`에 두며, 기본 동시 미디어 작업 수는 1개다.
따라서 통합 메모리를 모델 추론과 영상 변환이 동시에 과도하게 점유하지 않는다.

재생목록·라이브·사설망 URL은 받지 않으며 유료·DRM·로그인 전용 콘텐츠를
우회하지 않는다.
### yt-dlp 갱신과 복원

Talk 설정의 **웹·미디어 도구 → yt-dlp 다운로드 엔진**에서 업데이트를 확인하고 설치하거나 이전 버전으로 복원한다. 공개 안정판의 SHA256과 버전을 검증하고 실행 파일을 교체한다. GitHub 토큰이나 컨테이너 재시작 없이 다음 다운로드부터 적용된다.

- 호스트의 `${SPARKTALK_DATA_DIR:-$HOME/.local/share/sparktalk}/extra/media/bin`을 컨테이너의 `/var/lib/sparktalk-extra/media/bin`에 연결한다. 업데이트 파일은 `yt-dlp`, 복원본은 `yt-dlp.previous`다. 호스트의 실행 파일이 우선하며 없을 때 이미지 내장 버전을 사용한다.
- Talk와 `make up`은 폴더를 만들고 기존 `sparktalk_media_api_ytdlp-data` 볼륨의 실행 파일을 한 번 복사한다. 기존 파일과 볼륨은 보존한다. 독립 Compose를 직접 실행할 때는 같은 사용자와 데이터 경로로 `make media-init`을 먼저 실행한다.
- 영상 데이터 다운로드에서 HTTP 403이 발생하면 실패한 파일을 정리하고 주소·메타데이터·형식·원음·용량 조건을 다시 확인한 후 한 번만 재시도한다. 그래도 실패하면 Talk가 버전을 확인하고 새 버전이 있을 때 설치 버튼을 보여 준다. 설치 후에는 가져오기를 다시 요청한다.

독립 Compose 관리 명령은 다음과 같다. `make ytdlp-reset`은 호스트 실행 파일을 제거하고 내장 버전으로 돌아간다.

```bash
make media-init
make ytdlp-version
make ytdlp-update
make ytdlp-reset
```

## SSH API

SparkTalk 백엔드 전용 API다. 기본적으로 loopback에만 공개된다.

```bash
curl http://127.0.0.1:8699/health

curl -H 'Content-Type: application/json' \
  -d '{"host":"192.168.100.61","port":22,"user":"edp1096","key_id":"dgx-main"}' \
  http://127.0.0.1:8699/v1/ssh/check
```

`/v1/ssh/exec`은 NDJSON으로 `start`, `stdout`, `stderr`, `exit` 이벤트를
스트리밍한다. 이 API를 외부 네트워크에 직접 공개하지 않는다.

## 주요 환경변수

| 변수 | 기본값 | 의미 |
|---|---:|---|
| `SPARKTALK_EXTRA_COLLECTOR_PORT` | `8695` | Collector 호스트 포트 |
| `SPARKTALK_EXTRA_COLLECTOR_MAX_MB` | `256` | 수집 원문 최대 크기 |
| `SPARKTALK_EXTRA_COLLECTOR_MAX_CONCURRENCY` | `1` | 동시 브라우저·HTTP 수집 수 |
| `SPARKTALK_EXTRA_MEDIA_PORT` | `8690` | Media 호스트 포트 |
| `SPARKTALK_EXTRA_SSH_PORT` | `8699` | SSH 호스트 포트 |
| `SPARKTALK_EXTRA_SSH_DATA_DIR` | 사용자 데이터 폴더 | 전용 키와 known_hosts 위치 |
| `SPARKTALK_EXTRA_SSH_MAX_CONCURRENCY` | `2` | 동시 SSH 명령 수 |
| `SPARKTALK_EXTRA_SSH_MAX_OUTPUT_MB` | `4` | 명령당 원문 출력 상한 |
| `SPARKTALK_EXTRA_SSH_TIMEOUT_SECONDS` | `300` | 서버측 최대 명령 시간 |

서드파티 재배포 고지는 `THIRD_PARTY_NOTICES.md`를 참고한다.

## 앱 내장 자산

이 디렉터리가 지원 서비스 코드와 Compose의 원본이다. `services.json`에 서비스 메타데이터를 둔다.
`util/talk`에서 `make support-assets`로 내장 자산을 생성하고 `make support-assets-check`로 검증한다.
Media·Collector·SSH 이미지는 `0.1.0`, Documents는 `0.4.0`을 사용한다.
앱에서는 설정 → 시스템 → 지원 서비스에서 준비·시작·중지·재시작한다. 모델 세트 제어와 독립적이다.

### SSH file download (SSH service 0.3.0)

`POST /v1/ssh/download` accepts the same registered target fields as `/exec`,
plus an absolute `path`, required `max_bytes` from Talk’s attachment policy,
and optional `timeout_seconds`. It reads a regular non-symlink file via SFTP, using the existing key store and
host-key checks. Transfers time out after at most 5 minutes. A private staging file under the persistent state directory’s `transfers/`
folder (not memory-backed `/tmp`) is removed on every exit; only a complete transfer returns binary
HTTP 200 with Content-Length, Content-Disposition and X-Content-SHA256.
Directories must first be archived with the existing SSH command tool.
Talk verifies size and SHA-256 before saving an attachment. No web server on
the target machine or target-to-browser connectivity is needed.
