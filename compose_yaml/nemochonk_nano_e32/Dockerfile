FROM vllm/vllm-omni@sha256:83ed4af2c538c67cb594874f64ab6eec0dcdde577f084cc99193a55d3d2c8c71
LABEL org.opencontainers.image.source="https://github.com/edp1096/dgx_spark_init"
WORKDIR /work/src
COPY LICENSE NOTICE constraints.txt all_patches.diff direct.diff /opt/e32/
RUN git init -q && git remote add origin https://github.com/mistral/Mistral5-NemoChonk-Preview.git && \
    git fetch --depth=1 origin 16916ca8d880553d3fa46e40715654c1b6d2f2c3 && git checkout -q FETCH_HEAD && \
    git apply /opt/e32/all_patches.diff /opt/e32/direct.diff
RUN uv venv --seed --system-site-packages --python /usr/bin/python3 /work/venv && \
    /work/venv/bin/pip install --no-cache-dir 'setuptools>=78.1.1,<81' setuptools-rust==1.13.0 'setuptools-scm>=8'
RUN curl -fsSL --retry 4 -o /tmp/vllm.whl 'https://wheels.vllm.ai/5443de9e975463966b139b7d0432f074b3f0cfc2/vllm-0.35.0rc1.dev1031%2Bg5443de9e9-cp311-abi3-manylinux_2_28_aarch64.whl' && \
    echo '580cdc7b90b56f04fa707fa7a9bd03b9415faa99655034de06d788d24af5f65a  /tmp/vllm.whl' | sha256sum -c - && \
    VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_LOCATION=/tmp/vllm.whl VLLM_MAIN_CUDA_VERSION=13.2 \
    /work/venv/bin/pip install --no-cache-dir -e . --no-build-isolation -c /opt/e32/constraints.txt && unlink /tmp/vllm.whl
WORKDIR /work
ENV PYTHONPATH=/work/src VLLM_PLUGINS="" HF_HUB_OFFLINE=1 HF_HOME=/tmp/hf \
    TRITON_CACHE_DIR=/cache/triton VLLM_CACHE_ROOT=/cache/vllm FLASHINFER_WORKSPACE_BASE=/cache/flashinfer \
    TORCHINDUCTOR_CACHE_DIR=/cache/inductor CUDA_CACHE_PATH=/cache/nv
ENTRYPOINT ["/work/venv/bin/vllm","serve"]
