# Gemma 4 26B A4B · SGLang

SparkTalk에서 **Gemma 4 26B A4B**를 선택한다. Talk 호스트 한 대에서 실행한다. 31B와 별도 프리셋이며 60번 워커가 필요 없다.

- [Huihui NVFP4 본체](https://huggingface.co/edp1096/Huihui-Gemma-4-26B-A4B-it-NVFP4)와 [Google 26B용 assistant](https://huggingface.co/google/gemma-4-26B-A4B-it-assistant)를 사용한다. 다운로드 전에 Hugging Face 계정의 가중치 접근 권한을 확인한다.
- Talk에서는 127.0.0.1:18026으로 연결한다. 단독 Compose의 기본 포트는 8000이다. 두 방식은 컨테이너 이름을 공유하므로 동시에 실행하지 않는다.
- TP1, FP8 KV, 최대 동시 요청 1개다. 1,048,576토큰 설정은 기본 262,144토큰에서 위치 보간한 실험값이다. 원본 config.json은 수정하지 않는다.
- 단독 실행은 이 폴더에서 `docker compose up -d --build`를 사용한다. 가중치는 HF 캐시 아래 각 저장소 이름의 디렉터리에 두어야 한다.
- Talk용 Compose는 compose.talk.yaml이다. 소스 수정 후 util/talk에서 `go run ./cmd/package-support`를 실행해 내장 파일을 갱신한다.

## 61번 실측 · 2026-12-19

Talk 세트 편집에서 초안 생성 가속을 끄거나 MTP 1·2·3단계를 선택하고 모델을 다시 시작한다. 기본 MTP3을 유지한다. 기존 [SGLang NEXTN 방식](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/Google/Gemma4.mdx)을 사용하며 이 이미지에서는 Gemma assistant를 FROZEN_KV_MTP로 인식한다. [다른 GB10용 체크포인트](https://huggingface.co/tenhkspark/gemma-4-26B-A4B-NVFP4-lmhead)의 MTP2 권고를 참고했다. 해당 가중치나 서빙 이미지는 사용하지 않았다.

단일 요청, 추론 OFF, 온도 0, 최대 150토큰, 간단한 계산으로 워밍업 후 각 항목 5회씩 측정했다. 아래 수치는 **출력 토큰 수를 요청 전체 소요 시간으로 나눈 값**이다. 프리필과 통신 시간이 포함되므로 순수 디코드 속도와 다르다. 캐시를 비우지 않았고 매회 출력 길이가 달랐다.

| 문맥·가속 | 한국어 대화 | 영한 산문 | Python 코드 | 일한 만화 대사 |
|---|---:|---:|---:|---:|
| 1M · MTP3 | 60.73 | 52.88 | 78.55 | 63.29 |
| 1M · MTP2 | 61.73 | 60.63 | 71.92 | 62.66 |
| 1M · 꺼짐 | 50.26 | 48.71 | 50.20 | 48.42 |
| 256K · MTP3 | 61.82 | 54.34 | 77.64 | 56.34 |

산문은 MTP2에서 평균 소요 시간이 0.748초에서 0.638초로 줄었다. 만화 대사는 MTP3 0.547초, MTP2 0.556초였다. 코드는 첫 함수명이 요청한 unique_sorted와 다른 사례가 모든 설정에서 발생했다. 150토큰 제한에 걸린 코드 응답은 표 순서대로 1·4·3·1건이다. 중단된 응답도 통계에 포함했다. 추론 ON의 짧은 계산과 두 도시의 개별 날씨 도구 호출 생성은 네 구성 모두 성공했다. 외부 날씨 조회는 실행하지 않았다.

서버 로그에 FP8 KV 스케일이 없어 1.0을 사용한다는 경고가 있었다. 1M은 설정과 메모리 할당만 확인했다. 1M 길이의 품질은 검증하지 않았다. SGLang 시작 시 freeze_gc가 API 준비 전에 실패하는 경우가 있었으나 이후 상태 확인과 생성은 성공했다.

[최소·최대·평균·중앙값과 개별 측정값](benchmark.json)
