import os
from pathlib import Path

MODEL = "google/embeddinggemma-2"
REVISION = "914f7f89142e33e77833254d9c9b90c3cef7303b"
BGE_MODEL = "BAAI/bge-reranker-v2-m3"
BGE_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
BGE_FILES = ["config.json", "model.safetensors", "sentencepiece.bpe.model",
             "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"]


def bge_dir():
    return Path(os.environ.get("BGE_MODEL_DIR") or Path(os.environ.get("MODEL_DIR", "/models")) / "bge")


if __name__ == "__main__":
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL, revision=REVISION, local_dir=os.environ.get("MODEL_DIR", "/models"),
                      ignore_patterns=["*.md", ".gitattributes"])
    try:
        snapshot_download(BGE_MODEL, revision=BGE_REVISION, local_dir=bge_dir(), allow_patterns=BGE_FILES)
    except Exception as exc:
        print(f"Optional BGE preparation failed ({type(exc).__name__}), embedding remains available", flush=True)
