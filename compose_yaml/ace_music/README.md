# SparkTalk 음악 생성

[ACE Music](https://acemusic.ai) v1 Flash로 쇼츠 배경음악과 채팅 첨부용 음악을 만듭니다. 작업마다 Tensa를 별도 프로세스로 실행합니다. 완료, 취소, 실패 시 프로세스 그룹을 정리합니다. 쇼츠에는 기본으로 무보컬 연주곡을 넣고 내레이션 중에는 음량을 낮춥니다. “음악 없이”라고 요청하면 생성을 건너뜁니다.

## 입력과 출력

Talk의 `music_generate` 도구에서 `model`은 `ace-music-v1-flash`입니다. `prompt`는 5~2,000자, `duration_seconds`는 1~120초 정수(기본 30), `seed`는 0~2,147,483,647(기본 42)입니다. 선택 항목인 `bpm`에는 30~300을 지정합니다. 별도 곡에 보컬을 넣으려면 `lyrics`와 필요에 따라 `language`(예 `ko`)를 지정합니다. 설명과 가사의 합계는 4,096자까지입니다. 가사가 들어오면 악보 생성 단계도 실행합니다. 쇼츠는 가사와 악보 없이 연주곡을 만듭니다.

로컬 워커의 `POST /v1/music/generate`는 48 kHz 스테레오 PCM24 WAV를 Base64로 인코딩한 `audio`, `mime_type`, `metadata`를 반환합니다. 메타데이터에는 시드, 버전, 생성 시간, 실제 디코딩 길이, 샘플 수 보정량, 감쇠 직전 마지막 1초의 100ms별 RMS, 음량, 무음 구간, 해시가 담깁니다. 응답의 `lm_bits`는 8이고 `pcm_bits`는 24입니다. `GET /health`와 `GET /v1/runtime/memory`로 상태를 확인합니다. 워커는 127.0.0.1의 8727 포트에서 Talk의 자원 관리하에만 사용합니다.

길이를 지정해도 모델이 먼저 종료할 수 있습니다. 4%와 1초 중 작은 값까지의 오차는 Rubber Band R3로 음높이를 유지하며 재생 시간을 맞춥니다. 1초 요청에는 음악 토큰 한 개에 해당하는 40ms까지 허용합니다. 원래 길이가 맞으면 이 과정을 생략합니다. 초과 오차는 실패로 처리합니다. 최종 윈도까지 디코딩한 뒤 길이, 유효한 신호, 꼬리 무음을 확인합니다. 쇼츠는 1차에서 목표 길이를 요청하고 조기 종료나 잘못된 음원에 한해 최대 두 번 시드를 바꿔 다시 만듭니다. 반복이나 무음 채우기를 쓰지 않습니다. 끝 음량이 크면 마지막 0.4초 이내에서 부드럽게 감쇠시킵니다. 파형 검사는 선율의 종지나 가사 전달력, 무보컬 준수를 판별하지 못합니다.

## 설치와 출처

Talk는 `models.json`에 고정한 BF16 언어 모델, DiT, 디코더를 `$HF_CACHE/edp1096/music-studio/ace-music-v1-flash` 아래에 받아 읽기 전용으로 연결합니다. `Dockerfile.ace`에서 [Tensa v0.6.2](https://github.com/tyrchen/tensa/tree/9679a9785b74a87ad2f656fa2d74f11b2733eb93) 소스에 `tensa.patch`를 적용해 CUDA 음악 기능만 빌드합니다. 기본 실행 예산은 12 GiB입니다. 언어 모델과 DiT 텍스트 인코더는 적재할 때 INT8로 양자화하고 DiT 본체는 BF16을 유지합니다. 별도 양자화 파일은 필요하지 않습니다. 보컬 언어를 지정하면 음악 계획과 가사 처리에 반영합니다. 쇼츠는 24비트 원본과 믹싱용 트랙을 보존하고 최종 영상에는 AAC로 담습니다.

- [공식 소스](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/1ee16916bcb5a328ee014b781f3a5b8cdabcbc09)와 [코드 라이선스](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE)
- [가중치](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/tree/24af681c6be59f85cca8213a898de2e0b854ea04)와 [Community License](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE)

가중치를 사용한 제품을 타인에게 제공하거나 상업적으로 사용할 때는 위 가중치 약관의 표시·매출·서비스 조건을 확인하세요. 개별 음원이나 완성 영상에 표시 문구를 삽입하지 않습니다.
