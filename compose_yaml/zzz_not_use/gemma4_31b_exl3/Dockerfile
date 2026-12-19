FROM nvcr.io/nvidia/pytorch:26.07-py3@sha256:2140e699b3beaf7f96a0081fd9c9406bc3832b435cdb60dfa2d261f7d2f34a1c AS base
ENV TORCH_CUDA_ARCH_LIST=12.1 MAX_JOBS=7 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 OMP_NUM_THREADS=2 EXL3_INT8_GEMV=0 PYTHONDONTWRITEBYTECODE=1
RUN --mount=type=bind,source=wheels,target=/wheels python3 -m pip install --no-cache-dir --no-deps --no-index /wheels/*.whl
FROM base AS compile
WORKDIR /src
COPY setup.py pyproject.toml README.md requirements.txt LICENSE ./
COPY exllamav3/ exllamav3/
RUN python3 setup.py build_ext --inplace
FROM base AS engine
WORKDIR /opt/exl
COPY --from=compile /src/exllamav3/ exllamav3/
COPY --from=compile /src/exllamav3_ext*.so /src/LICENSE ./
ENV PYTHONPATH=/opt/exl
ENTRYPOINT ["python3","-u","/opt/exl/server.py"]
FROM engine AS release
LABEL org.opencontainers.image.source="https://github.com/edp1096/dgx_spark_init" org.opencontainers.image.title="Gemma 4 31B EXL3 MTP9 for DGX Spark" org.opencontainers.image.description="SparkTalk TP1 with ExLlamaV3 1.7.4 and a native OpenAI-compatible server. Weights are mounted separately."
COPY server.py /opt/exl/server.py
