# DeepSeek V4.1 Flash 1214 YAQA

Talk의 `ds41`은 두 DGX Spark에서 74k1 YAQA EXL3 2.86bpw와 Mia TensorFold를 사용한다. 문맥은 1,048,576토큰이다. `MODEL_VARIANT=official`은 YAQA 원본을, `abliterated`는 별도로 준비한 YAQA 오버레이를 읽는다. 설치된 Diablo 오버레이는 10~35층에 적용된다.

텍스트용 런타임 설정은 `DSV41_RUNTIME=mia-yaqa`, `DSV41_VISION=0`이다. `DSV41_PENALTIES=1`이면 패널티를 지원하는 엔진을 사용한다. 실제 패널티 값과 추론 강도는 대화 설정에서 지정한다.

[운영 파일과 캐시 경로](../internal/orchestrator/recipe_sources/ds41/README.md)와 [패널티 지원 이미지 빌드](../deploy/yaqa-sampling/README.md)를 참고한다. 두 호스트의 실행 파일과 모델을 준비한 뒤 Talk가 배포한 디렉터리에서 `bash manage.sh validate`를 실행하면 모델을 올리지 않고 필수 파일을 확인할 수 있다.

## micachi 50%

`DSV41_WEIGHTS=micachi-50`에서 `official`은 micachi EXL3 2.8bpw 순정, `abliterated`는 10~35층의 wo_b를 원본과 Diablo 사이에서 50%로 보간한 뒤 EXL3로 다시 양자화한 모델이다. 두 장비 모두 `micachi-assets`를 사용한다. 순정은 `micachi`, 패치본은 `micachi-diablo-50` 디렉터리와 각자의 준비 캐시를 사용한다. 이 옵션을 생략하면 YAQA 설정을 유지한다.

## joaosump 2.25bpw + micachi MTP

`DSV41_WEIGHTS=joaosump-50`에서 `official`은 `joaosump-stock`, `abliterated`는 `joaosump-d50`을 읽는다. 두 구성 모두 micachi의 MTP 텐서 4,839개와 전용 `joaosump-assets`를 사용한다. 패치본은 10~35층의 wo_b에 Diablo 50%를 적용한 뒤 6bit EXL3로 양자화한 `diablo6.safetensors`를 추가로 읽는다. 준비 캐시, 세션과 캘리브레이션은 각 모델 경로명으로 분리한다.

### 영상 내용 확인

joaosump에서 `DSV41_VISION=1`과 `DSV41_PENALTIES=1`을 함께 사용할 수 있다. 헤드와 워커가 동일한 GHCR 이미지 `ghcr.io/edp1096/tsfold-dsv41f1214-exl3`를 사용한다. 헤드 컨테이너에서만 비전 프로세스가 이미지 내부의 BF16 ViT, Aligner, 이미지 특수 토큰을 불러온다. 헤드와 비전 프로세스는 메모리 예산을 공유하며 현재 설정은 61번 102GiB, 60번 96GiB다.

Talk의 `DeepSeek-V4.1-Flash-TF` 기본값은 원본 영상이다. 112 MiB까지 전송하며 Mia 비전 서버가 시간 정보와 함께 기본 32장을 추출한다. 비전 요청 전체 한도 160 MiB에 Base64 인코딩과 대화가 포함된다. `/v1/models`의 `video: false`와 별개로 이 구성은 비전 프로세스에서 `video_url`을 처리한다.

112 MiB를 넘거나 사용자가 대표 프레임을 선택하면 Extra Media가 추출한 4×2 JPEG를 512×512 프레임 8장으로 분리해 시간순으로 전달한다. ASR이 활성화돼 있으면 전사문도 전달한다. 짧은 동작이나 작은 글자는 샘플링 결과만으로 판별하기 어려울 수 있다.
