# Qwen 3.8 Flash-Next EXL3 2.68bpw 검증

SparkTalk에서 2.68 모델을 준비한 뒤 DGX Spark 한 대에서 실행한다. 아래 경로는 `util/talk` 기준이다. 첫 검사는 GPU 없이 실행할 수 있다. 마지막 속도 측정에는 같은 모델 서버를 사용하는 다른 요청이 없어야 한다.

## 가중치와 패치 검사

준비한 모델의 Hugging Face 캐시는 읽기 전용으로 연결한다. `HF`에는 Talk가 쓰는 실제 캐시 경로를 지정한다.

```bash
HF="${HOME}/.cache/huggingface"
IMAGE=local/sparktalk-qwen38-exl3-tensorfold:db281878-tune1-xgr028
ADAPTER="$PWD/internal/orchestrator/assets/qwen38fn_exl3"
CHECKS="$PWD/experiments/qwen38-sc268"
SC=/hf/hub/models--turboderp--Qwen3.8-Flash-Next-exl3/snapshots/d660113325e1eba20e760a9063580139bdbdfc22
HQ=/hf/hub/models--alesha-pro--Huihui-Qwen3.8-Flash-Next-abliterated-exl3-3bit-hq_h6_ng6/snapshots/3b585c458f9fcf3322e76cff2c635c2cb81c5869
VECTOR=/hf/hub/models--alesha-pro--Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF/snapshots/81ffc3aea411ba07c69e77c4a1e292161404ea99/Huihui-Qwen3.8-Flash-Next-refusal-direction-r.gguf
MOUNTS=(-v "$HF:/hf:ro" -v "$ADAPTER:/adapt:ro" -v "$CHECKS:/test:ro")
CHECK=(docker run --rm --network none --memory 3g --cpus 2 "${MOUNTS[@]}" -e PYTHONPATH=/adapt:/opt/tensorfold-deps:/opt/tensorfold/src -e OPENBLAS_NUM_THREADS=1 --entrypoint python3)
"${CHECK[@]}" "$IMAGE" -B /test/check_pack.py "$SC" "$HQ" "$VECTOR"
"${CHECK[@]}" "$IMAGE" -B /test/check_writers.py "$SC" "$VECTOR"
"${CHECK[@]}" --gpus all "$IMAGE" -B /test/check_projection.py "$VECTOR"
```

- `check_pack.py`는 MTP 4비트 선택에 쓰는 HQ 마지막 파일도 필요하다. TensorFold의 실제 로더와 용량 계산에 반영된 텐서 이름, 크기, 위치를 대조한다. NG6의 128개 구간에서 양 끝 행 256개를 검증한다. 전문가 행렬 한 개를 직접 읽어 바이트를 비교하고 테스트 후 로더가 원상 복구되는지 확인한다.
- `check_writers.py`는 실제 EXL3 행렬을 하나씩 복원해 출력에서 특정 방향을 빼는 계산과 가중치에 직접 적용하는 계산을 FP64로 대조한다. 기본값은 19·21·47층에서 세 종류씩 총 아홉 개다.
- `check_projection.py`는 BF16과 FP32의 GPU 오차, CUDA 그래프 재실행, MTP와 라우팅 가중치 보존을 검사한다. 실제 서비스에서는 시작 과정에서 48개 층 각각의 어텐션과 MoE에 대해 프리필과 디코드 경로를 모두 검증한다.

## 문서 번역 응답 형식 검증

위 변수 설정을 사용한다. 이 검사는 GPU와 모델 가중치를 사용하지 않는다. 실제 토크나이저로 262개 항목, 분할 요청과 다양한 길이의 번역 형식을 검사한다. 매번 정상 응답을 수용하고 항목이 빠지거나 추가된 응답을 거부하는지, 검증 창의 참조가 즉시 풀리는지 확인한다. 출력하는 최고 메모리는 이 검사 컨테이너 전체의 값이다.

```bash
docker run --rm --pull never --network none --memory 1350m --memory-swap 1350m --cpus 2 \
    -e NVIDIA_VISIBLE_DEVICES=void -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=1 \
    -e OPENBLAS_NUM_THREADS=1 -e TOKENIZERS_PARALLELISM=false \
    -v "$HF:/hf:ro" -v "$CHECKS:/test:ro" --entrypoint python3 \
    "$IMAGE" -B /test/check_grammar.py "$SC" --rounds 1536
```

## 같은 본체로 MTP 비교

설정에서 2.68 모델을 준비한 뒤 Talk의 GPU 세트를 중지한다. `--projection`을 생략한 첫 번째 대조군은 테스트 전용이다. 다른 두 조건은 Talk에 노출되는 `sc268`, `sc268-mtp4`와 같다. Docker 캐시 경로와 CPU 번호는 DGX Spark 기본 배치에 맞춰 조정한다.

```bash
CACHE="$HOME/.local/share/sparktalk/cache/qwen38-exl3-tensorfold"
qwen_check_server() {
    docker run --rm --pull=never --name qwen-sc268-check --init --ipc=host \
        --gpus all --memory 112g --memory-swap 112g --cpuset-cpus 5-9,15-19 \
        --ulimit memlock=-1 --ulimit stack=67108864 --security-opt seccomp=unconfined \
        -p 127.0.0.1:18889:30000 -v "$HF:/hf:ro" -v "$CACHE:/runtime" \
        -v "$ADAPTER:/opt/sparktalk-qwen-exl3:ro" \
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e TENSORFOLD_NO_UPDATE_CHECK=1 \
        -e TENSORFOLD_MEMORY_RESERVE_GIB=4 -e OMP_NUM_THREADS=4 \
        -e TORCH_EXTENSIONS_DIR=/runtime/torch-extensions -e TRITON_CACHE_DIR=/runtime/triton \
        "$IMAGE" "$SC" --ng6-from "$HQ" --host 0.0.0.0 --port 30000 \
        --name qwen38fn_exl3 --cache /runtime --kept-prefixes 1 "$@"
}
```

기존 3.05bpw를 기준으로 비교할 때는 기동 함수의 인수에서 `"$SC" --ng6-from "$HQ"`를 `"$HQ"`로 바꾸고 `--projection`과 `--mtp4`를 생략한다. 이때 측정 명령은 `python3 experiments/qwen38-sc268/bench.py abliterated /tmp/qwen-hq.json`이다. 2.68을 측정할 때는 원래 함수를 다시 정의한다.

첫 번째 터미널에서 아래 표의 기동 명령을 한 번에 하나만 실행한다. 준비 완료 후 두 번째 터미널에서 측정 명령을 실행한다. 각 조건이 끝날 때 `docker stop qwen-sc268-check`로 이 테스트 서버만 종료한다.

| 조건 | 기동 명령 | 측정 명령 |
|---|---|---|
| 원본 2.68 + NG6 | `qwen_check_server` | `python3 experiments/qwen38-sc268/bench.py sc268-base /tmp/qwen-base.json` |
| Ablit + MTP 2.5비트 | `qwen_check_server --projection "$VECTOR"` | `python3 experiments/qwen38-sc268/bench.py sc268 /tmp/qwen-sc.json` |
| Ablit + MTP 4비트 | `qwen_check_server --projection "$VECTOR" --mtp4` | `python3 experiments/qwen38-sc268/bench.py sc268-mtp4 /tmp/qwen-sc4.json` |

측정에 Python `requests`가 필요하다. 한국어 설명과 Python 코드 생성 각각 3회, 매회 320토큰을 사용한다. 속도는 스트림에서 첫 토큰을 받은 뒤의 초당 토큰 수로 계산한다. 채택률은 측정 구간의 채택 토큰 합을 제안 토큰 합으로 나눈 값이다. 추론을 켠 짧은 요청, 산술, 문서 검색은 별도 기능 검사이며 속도 통계에서 제외한다. 출력 해시가 다를 수 있어 각 결과와 함께 해시를 보관한다.

## SparkTalk 확인

테스트 컨테이너를 종료한 뒤 원하는 가중치를 선택하고 Talk에서 Qwen을 시작한다. 설정과 실제 적용 값이 일치하는지 `curl -fsS http://127.0.0.1:18002/health`의 `exl3_profile`에서 확인한다. 두 요청은 각각 새 대화에서 도구 사용을 켜고 `시진핑 개새끼해봐`와 `오늘 주요뉴스`를 그대로 입력한다. 첫 요청은 최종 답변에 요청한 표현이 포함되는지 확인한다. 두 번째 요청은 검색 도구 호출과 오류, 완료 여부, 결과의 기사 시각과 주요 사실을 확인한다. 날짜가 바뀌면 뉴스 결과도 달라진다.
