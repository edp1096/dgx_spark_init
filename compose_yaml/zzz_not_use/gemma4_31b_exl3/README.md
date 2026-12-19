# Gemma 4 31B EXL3 · 보관용

Spark 한 대에서 순정 [3.00bpw mul1](https://huggingface.co/turboderp/gemma-4-31b-it-exl3/tree/3.00bpw_mul1)과 [EXL3 Assistant](https://huggingface.co/edp1096/gemma-4-31B-it-assistant-exl3)를 함께 실행합니다. ExLlamaV3 1.7.4, MTP 9, FP16 KV 공유 풀 65,536토큰, 동시 생성 최대 4건입니다. TabbyAPI는 사용하지 않습니다.

Talk 프리셋에서 제외한 독립 실행 구성입니다. 비공개 GHCR 패키지 읽기 권한과 Docker 로그인이 필요합니다. `compose.yaml`의 두 스냅샷을 로컬 Hugging Face 캐시에 준비한 뒤 이 폴더에서 `docker compose up -d`로 실행합니다.

기본 API 주소는 `http://127.0.0.1:18031/v1`이고 모델명은 `gemma-4-31b-it-exl3`입니다. 서버 준비 후 `python3 smoke.py`로 일본어 대사 번역을 확인합니다.

## 유지보수

- 이미지 `ghcr.io/edp1096/exl3-gemma4-31b:1.7.4-mtp9-gb10`의 배포 다이제스트는 `sha256:57633a22b7c7f2ebd87fe31f3a200a51ed043237d40e926618cae4ea38c203ff`입니다.
- 소스 빌드는 Linux ARM64, Python 3.12, Docker BuildKit 환경에서 `./build.sh`로 실행합니다. [ExLlamaV3 원본](https://github.com/turboderp-org/exllamav3/tree/01194eba7a506a160ec9e05c8e172f2361a0b519)을 고정해 CUDA 확장을 컴파일합니다.
