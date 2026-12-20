ARG FISH_BASE_IMAGE=ghcr.io/edp1096/sglang-qwen38-qad:sm121-v5@sha256:c79141f03a89b8888920f629ac638a6915eec5abb0dabe75688977c3c58b75f5
FROM ${FISH_BASE_IMAGE} AS builder
WORKDIR /build/drama
ARG DRAMA_REV=3dd8d74dc23c5d361820dbf690a74ae44b9a13d2
ENV CUDA_PATH=/usr/local/cuda DRAMA_CUDA_ARCH=sm_121 CARGO_PROFILE_RELEASE_DEBUG=0
RUN git init -q && git fetch --depth 1 https://github.com/apiplant/drama-rs.git "$DRAMA_REV" \
 && git checkout -q --detach FETCH_HEAD && test "$(git rev-parse HEAD)" = "$DRAMA_REV" \
 && cargo build --release --locked --bin drama \
 && mkdir /fish-bin && cp target/release/drama LICENSE /fish-bin/ \
 && cp -L /usr/local/cuda/lib64/libcudart.so.13 /usr/local/cuda/lib64/libcublas.so.13 /usr/local/cuda/lib64/libcublasLt.so.13 /fish-bin/
FROM python:3.12-slim@sha256:7a8b475003c4fe15a2cd4e55e5cfc2f3560bdc9333d624f24cdd6d4340fd7a17
RUN pip install --no-cache-dir fastapi==0.141.1 httpx==0.28.1 pydantic==2.13.4 uvicorn==0.52.3
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY --from=builder /fish-bin/*.so.13 /usr/local/lib/
COPY --from=builder /fish-bin/LICENSE /usr/share/doc/drama-rs/LICENSE
COPY --from=builder /fish-bin/drama /bin/drama
RUN ldconfig && /bin/drama --version
RUN ln -s /checkpoint/snapshots/1fce9bd21d46a0311294aebfad19f994df90902f /models
WORKDIR /opt/fish
COPY voices/ ./voices/
COPY api.py speech.py voice_catalog.py reference.wav reference-uncle-fu.wav ./
ENTRYPOINT ["python", "api.py"]
