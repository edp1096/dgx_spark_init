# SparkTalk 쇼츠 제작

채팅에서 주제와 원하는 길이를 알려 주면 세로형 MP4(720×1280 작업 화면에서 1080×1920으로 확대, 24fps)를 만듭니다. 진행 상황과 완성 영상은 같은 대화에 표시됩니다. 쇼츠 프로젝트에서 완성본을 검토한 뒤 YouTube 연속 예약을 승인할 수 있습니다.

## 요청 예시

- “성철 스님 어록으로 30초 쇼츠 만들어 줘.”
- “내레이션 없이 자막과 음악만 넣어 줘.”
- “배경음악은 빼고 두 사람이 번갈아 읽어 줘.”
- “첨부한 사진에서 나뭇잎이 바람에 흔들리는 짧은 영상 만들어 줘.”

## 기본 동작

- 쇼츠에는 내레이터 한 명의 목소리와 자막, [ACE Music](../ace_music/README.md) 연주곡이 들어갑니다. 내레이션이 나올 때는 음악 소리가 작아집니다.
- 내레이션과 음악을 모두 끄려면 “무음으로 자막만 넣어 줘”라고 요청하세요. 수정할 때는 기존 음성·음악 설정이 유지됩니다.
- 사진으로 만든 영상은 원본 비율을 유지합니다. 음성 파일을 첨부해 목소리를 등록하거나 별도 WAV를 만들 수도 있습니다.
- 채팅에서 작업을 중지하거나 중단된 작업을 재개할 수 있습니다. 완성본을 수정하면 새 버전으로 저장됩니다.

내레이션과 음성 미리 듣기는 Talk를 통해 Fish 서버의 `drama-rs-q4` 모델을 호출합니다. 기존 음성과 완료된 작업은 유지됩니다. 예전 모델로 만든 장면을 다시 편집할 때는 새 모델로 내레이션을 합성합니다.

## 개발 참고

워커 이미지에서 `python3 -m unittest discover -v`로 테스트합니다.

영상 합성에는 [HyperFrames](https://github.com/heygen-com/hyperframes), [Manim](https://github.com/ManimCommunity/manim), [Lottie](https://github.com/airbnb/lottie-web)를 사용합니다. [Fish Drama3](https://huggingface.co/fishaudio/drama-3)를 상업적으로 이용할 때는 [Community License](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE)의 매출 기준과 호스팅 조건을 확인하세요.

Built with Fish Audio.

## 음악과 컷 편집

생성한 BGM을 분석해 24fps 기준 4프레임 이내의 가까운 박자에 컷을 맞춥니다. 박자가 불분명하면 원래 타이밍을 유지합니다. 음성만 바꾸는 작업은 기존 컷을 유지합니다. 내레이션이 있는 장면에서는 음성 사이의 여유 구간만 사용합니다. 연속 영상의 경계에서 같은 프레임이 확인되면 다음 컷에서 한 장을 건너뛰고 총 길이를 유지합니다.

박자 분석, 연속 컷과 대본 끝 검사에는 [Imagination Studio](https://github.com/Keys-Wasserman/Imagination-Studio-by-keys-Wasserman/tree/c705104dbfcd9ab5ce9af4a436c051578c133454)의 알고리즘을 수정해 적용했습니다. 원저자는 Keys (github.com/drowzeys)와 Sam Wasserman / Wasserman Productions (wassermanproductions.com)입니다. [Apache 2.0](LICENSE-Imagination-Studio)과 [원본 고지](NOTICE-Imagination-Studio)를 포함합니다.
