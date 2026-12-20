"""Fish batch contract shared by narration and voice previews."""

MODEL = "drama-rs-q4"
WEIGHTS = "https://huggingface.co/apiplant/drama-q4"


def check_model(response):
    if response.get("model") != MODEL:
        raise ValueError(f"음성 합성 모델이 일치하지 않습니다. Fish 서비스를 {MODEL} 버전으로 업데이트하세요.")
