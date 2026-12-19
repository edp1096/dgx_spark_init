FROM lmsysorg/sglang@sha256:12d3392bdc8be8d35e9a95f191df6aef99c5114bdbefd41bfdc7e760e6d25ec1
ARG TENSORFOLD_REVISION=db281878ddb836fd0df510d8771ecb7e0fe47d26
RUN git init /opt/tensorfold && git -C /opt/tensorfold remote add origin https://github.com/ashhart/TensorFold.git \
 && git -C /opt/tensorfold fetch --depth 1 origin ${TENSORFOLD_REVISION} \
 && git -C /opt/tensorfold checkout --detach FETCH_HEAD \
 && test "$(git -C /opt/tensorfold rev-parse HEAD)" = "${TENSORFOLD_REVISION}"
# TensorFold's grammar extra needs >=0.2.8. Keep SGLang's 0.2.1 installation
# intact and use the pinned CPython 3.12 ARM64 wheel only in this runtime.
RUN printf '%s\n' 'xgrammar==0.2.8 --hash=sha256:97732b6e5f11f21fd98a6cd9525241fc5f9d92f415329200a9adf8fc7453d8ec' > /tmp/grammar.txt \
 && python3 -m pip install --disable-pip-version-check --no-cache-dir --no-deps --only-binary=:all: \
      --require-hashes --target /opt/tensorfold-deps -r /tmp/grammar.txt \
 && rm /tmp/grammar.txt
ENV PYTHONPATH=/opt/tensorfold-deps:/opt/tensorfold/src PYTHONUNBUFFERED=1 MAX_JOBS=1 TORCH_CUDA_ARCH_LIST=12.1
COPY grammar-window.patch /tmp/grammar-window.patch
RUN git -C /opt/tensorfold apply /tmp/grammar-window.patch \
 && python3 -c 'from importlib.metadata import version; assert version("xgrammar") == "0.2.8"' \
 && rm /tmp/grammar-window.patch
COPY launch.py prepare_vision.py compact_experts.py parallel_group.py paired_experts.py paired_experts.cu hc_f16.py ngram_gather.py qwen268.py projection.py /opt/sparktalk-qwen-exl3/
COPY video-limits.patch /tmp/video-limits.patch
RUN git -C /opt/tensorfold apply /tmp/video-limits.patch \
 && python3 -c 'from tensorfold.server.request_body import LIMIT; from tensorfold.vision.videos import DEFAULT_VIDEO_LIMITS as v; assert (LIMIT, v.max_encoded_bytes, v.max_total_encoded_bytes, v.max_frames) == (256<<20, 128<<20, 160<<20, 256)' \
 && rm /tmp/video-limits.patch
ENTRYPOINT ["python3", "-u", "/opt/sparktalk-qwen-exl3/launch.py"]
LABEL org.opencontainers.image.source="https://github.com/edp1096/dgx_spark_init" \
      org.opencontainers.image.url="https://github.com/edp1096/dgx_spark_init/tree/main/util/talk" \
      org.opencontainers.image.title="SparkTalk Qwen 3.8 Flash-Next EXL3 TensorFold" \
      org.opencontainers.image.version="db281878-tune1-xgr028-video1" \
      org.opencontainers.image.revision="db281878ddb836fd0df510d8771ecb7e0fe47d26" \
      org.opencontainers.image.description="Single DGX Spark TensorFold runtime with vision, xgrammar 0.2.8 and EXL3 adapters. Model weights mounted separately."
