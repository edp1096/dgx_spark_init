# Mistral 5 Nano · DGX Spark 한 대

SparkTalk에서 **Mistral 5 Nano**를 선택하면 Talk 호스트(기본 192.168.100.61)에서 vLLM E32를 실행한다. MTP 1토큰, 컨텍스트 1,048,576토큰, 동시 요청 최대 16개로 설정했다. 모델 메모리 예산은 100 GiB다. 이 수치는 실측 상한이 아니다.

- [NemoChonk 가중치 및 이용 조건](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)을 확인한다. Talk가 준비하는 파일은 Talk 호스트의 HF 캐시 아래 `mistralai/NemoChonk-Nano-95B-A7B-Preview`에 둔다. 이미지는 가중치를 포함하지 않는다.
- 최초 실행 시 Talk 호스트에서 이미지를 빌드하고 모델 로딩 중 INT4 양자화와 커널 컴파일을 진행한다. 이후 빌드 이미지와 컴파일 캐시를 재사용한다.
- 기본 추론은 꺼짐이다. `direct.diff`가 `reasoning_effort=none`을 Low로 변환하고 입력 끝에 빈 추론 구간을 추가한다. Low, High, Max는 원래 처리를 따른다.
- 단독 실행 시 이 폴더에서 `docker compose up -d --build`를 실행한다. 기본 주소는 `127.0.0.1:30161`, 상태 확인 경로는 `/health`, 모델 ID는 `nemochonk-nano`다. Talk 관리 모드는 다른 노드에서 접근하도록 모든 인터페이스에 포트를 연다. 신뢰하는 네트워크에서만 사용한다.

[Mistral vLLM 포크](https://github.com/mistral/Mistral5-NemoChonk-Preview)에 [Tech2wild E32 패치](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark/tree/340d87d68cd44bc9f7c4ee44d89de993028b1b9a)를 적용했다. 출처와 변경 사항은 NOTICE, Dockerfile, direct.diff에 기록했다.
