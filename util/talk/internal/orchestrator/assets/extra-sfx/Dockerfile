FROM nvcr.io/nvidia/cuda:13.1.1-devel-ubuntu24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl cmake g++ make git
WORKDIR /src
ARG SA3_REV=37b91ddc7416b127111f313593347da5ddd6fffa
ARG GGML_REV=b0281cbeb8a696aef5fef18965663d8aee7ca0d2
RUN curl -fSL --retry 3 https://codeload.github.com/betweentwomidnights/sa3.cpp/tar.gz/${SA3_REV} -o /tmp/sa.tgz && tar xzf /tmp/sa.tgz --strip-components=1 && mkdir -p ggml && curl -fSL --retry 3 https://codeload.github.com/betweentwomidnights/ggml/tar.gz/${GGML_REV} -o /tmp/gg.tgz && tar xzf /tmp/gg.tgz -C ggml --strip-components=1
RUN cmake -S . -B b -DSA3_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 -DCMAKE_BUILD_TYPE=Release && cmake --build b -j14 --target ggml
COPY worker.cpp tools/sa3-generate.cpp
RUN ln -sf libcuda.so /usr/local/cuda/targets/sbsa-linux/lib/stubs/libcuda.so.1 && cmake -S . -B b -DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,/usr/local/cuda/targets/sbsa-linux/lib/stubs && cmake --build b -j4 --target sa3-generate && mkdir /runtime && cp b/bin/sa3-generate /runtime/ && find b/ggml -type f -name 'libggml*.so*' -exec cp {} /runtime/ \; && cp LICENSE /runtime/LICENSE.sa3 && cp ggml/LICENSE /runtime/LICENSE.ggml

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=build /usr/local/cuda/targets/sbsa-linux/lib/libcudart.so.13.* /usr/local/lib/
COPY --from=build /usr/local/cuda/targets/sbsa-linux/lib/libcublas*.so.13.* /usr/local/lib/
COPY --from=build /runtime/ /usr/local/lib/
RUN ldconfig
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility OMP_NUM_THREADS=6
COPY api.py /app/api.py
CMD ["python3","-u","/app/api.py"]
