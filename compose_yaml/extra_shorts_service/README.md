# SparkTalk 쇼츠 제작

채팅에서 주제와 원하는 길이를 알려 주면 세로형 MP4(720×1280, 24fps)를 만듭니다. 진행 상황과 완성 영상은 같은 대화에 표시됩니다. 자동 업로드 기능은 없습니다.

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
