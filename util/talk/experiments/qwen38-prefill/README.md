# Qwen3.8 Flash-Next EXL3 프리필 재검사

같은 GB10 장비에서 SC268 두 설정을 번갈아 측정한다. 측정 중에 다른 대화가 들어오면 누적 카운터를 분리할 수 없어 스크립트가 중단된다. 실행 경로는 이 문서가 있는 디렉터리다. Python 3.10 이상과 requests, Talk 빌드에 쓰는 Go가 필요하다.

## 입력 준비

```bash
work=$(mktemp -d)
python3 -B fixtures.py "$work/fixtures"
```

`fixtures.py`는 Go 테스트에 임시 소스를 겹쳐서 서버의 실제 도구 요청을 기록한다. 외부 검색이나 운영 DB 접근 없이 메모리 내 테스트 서버가 두 번 응답한다. 한 세트는 저장된 기사 두 건을 읽고, 다른 세트는 인자를 비운 검색과 열기 요청을 보낸다. 각각 두 번째 요청에서 `workflow_start` 정의만 제거한 이전 형식도 만든다. 2026년 12월 16일에는 수정 전 코드와 수정 후 코드에서 따로 수집한 8개 JSON 객체와 대조했다.

## 전체 모델

전용 시험 서버에서 TensorFold `db281878ddb836fd0df510d8771ecb7e0fe47d26`과 [어댑터](../../internal/orchestrator/assets/qwen38fn_exl3)를 함께 사용한다. 2.68bpw 본체, NG6, Huihui 1.0, MTP 2.5비트, KV int8, `--kept-prefixes 1`을 유지한다. 프리필 묶음은 최대 2,048행이다. 서버를 처음부터 띄울 때 `SPARKTALK_EXL3_TILE_ROWS=16`으로 기준 경로를 선택하고 다음 기동 때 `32`로 바꾼다. 기존 Talk 서비스 대신 별도 컨테이너와 전용 런타임 캐시를 사용한다. HTTP 포트는 루프백에만 연결한다.

```bash
measure() {
    local stem="$work/$1" container="$2" url="http://127.0.0.1:18889"
    python3 -B replay.py "$stem.jsonl" --url "$url" --fixture "$work/fixtures/error" --decode &&
    python3 -B replay.py "$stem.success" --url "$url" --fixture "$work/fixtures/success" --repeat 0 &&
    python3 -B holdout.py "$stem.holdout" --url "$url" &&
    docker logs "$container" 2>&1 | grep 'done req-' > "$stem.stats"
}
```

각 기동에서 다른 요청을 보내기 전에 `measure baseline "$container"`와 `measure candidate "$container"`를 각각 한 번 실행한다. `/health`에서 기준 경로의 프로필은 `compact-parallel-v1`이다. 후보는 `exl3_prefill.profile=paired-prefill-v2`, `tile_rows=32`, `paired_calls` 48 이상, `hc_tile=[128,64,8,3]`, `ngram.workers=8`, `ngram.random_access=true`를 확인한다. 기동 시 컴파일이 실패하거나 지원하지 않는 GPU에서는 16행으로 돌아간다.

```bash
python3 -B compare.py "$work/baseline" "$work/candidate"
```

이 검사는 36개 요청을 순서대로 비교한다. 두 번의 준비 요청을 포함한다. 도구 사례의 응답은 8토큰에서 끊으며, 도구 재개 시 재사용량은 앞선 입력 길이에서 1을 뺀 값이어야 한다. 문서 검색은 확인 코드가 정확한지도 검사한다. `stream_ttft_s`는 내용, 도구 호출, 추론 중 첫 유효 스트림 이벤트가 도착한 시점이다. 실제 Talk에서 첫 본문이 보이는 시간과 구분한다. 전체 결과와 비교 범위는 [실측 기록](../../docs/qwen38-prefill.md)에 있다.

## CUDA 경계 검사

시험용 GPU에서 모델 없이 합성 가중치로 5개 입력 길이, 클리핑과 활성화 조합 4개, K2 5~12, 부분 타일과 빈 전문가를 검증한다. 컨테이너의 임시 파일은 종료와 함께 지워진다. TensorFold 기본 확장도 새로 빌드할 수 있다.

```bash
image=local/sparktalk-qwen38-exl3-tensorfold:db281878-tune1
adapter=$(realpath ../../internal/orchestrator/assets/qwen38fn_exl3)
docker run --rm --network none --pull never --gpus all \
  -v "$PWD/verify_fused.py:/verify_fused.py:ro" -v "$adapter:/patch:ro" \
  -e TORCH_EXTENSIONS_DIR=/tmp/extensions -e MAX_JOBS=1 \
  --entrypoint python3 "$image" -B /verify_fused.py --candidate /patch
```

운영 장비의 페이지 캐시는 건드리지 않는다. SSD 읽기량 실험은 별도 파일 사본에서 실행했고, 위 명령들은 해당 실험을 수행하지 않는다.

## FP4 Local과 2.68bpw 비교

두 런타임을 한 번에 하나씩 실행한다. [비교 기록](../../docs/qwen38-fp4-vs-sc268.md)과 같은 구성을 쓰려면 각 런타임의 기본 Talk 프로필에서 모델 이름만 `q38-test`로 맞춰 전용 서버를 시작한다. 측정 시 부가 서비스는 같은 GPU에서 구동하지 않았다. FP4 Local은 KV FP8, MTP 4개, EXL3는 KV int8, MTP 최대 5개를 사용한다. 양쪽 모두 비전 기능을 켜고 1M 창을 설정했다.

앞에서 생성한 `$work/fixtures/success` 경로를 두 모델에서 그대로 쓴다. 모의 입력은 로컬 자료만 사용하며 응답으로 생성된 도구 호출을 실행하지 않는다. 첫 시험의 준비 요청도 두 서버에서 똑같이 보낸다. 두 모델 모두 기동이 끝난 뒤 측정을 시작한다. 한 모델의 모든 요청을 주어진 순서대로 끝낸 뒤 다른 모델로 전환한다.

```bash
measure_timing() {
    local engine="$1" suite
    for suite in plain talk summaries news; do
        python3 -B timing.py "$work/$engine.$suite" --group "$suite" \
          --fixture "$work/fixtures/success" || return 1
    done
}
```

동일한 루프백 주소에 각각 서버를 띄운 다음 FP4 Local에서 `measure_timing fp`, EXL3에서 `measure_timing ex`를 실행한다. `timing.py`의 기본 주소는 `http://127.0.0.1:18889`이다. 포트가 다르면 `--url`로 지정한다. 수집이 끝난 후 측정값과 입력의 일치 여부를 확인한다.

```bash
python3 -B compare_timing.py "$work" --fixture "$work/fixtures/success"
python3 -B compare_timing.py ../../docs/qwen38-fp4-vs-sc268.json --fixture "$work/fixtures/success"
```

`plain`은 짧은 한국어와 코드 생성, 확인 코드 찾기, 57,667토큰 입력 후 생성을 다룬다. `talk`는 기사 조회 전후 입력 처리, 번역, 연산, 도구 요청과 재개를 다룬다. 기사 조회 전후 두 건은 출력 8토큰에서 검사한다. `summaries`는 도구 없이 자료를 요약하는 요청이다. 여기까지 온도 0과 top_p 1을 명시했다. `news`는 도구 목록과 모의 기사 두 건을 포함한 Talk 입력을 기본 온도 0.7과 medium으로 전송한다. 이 요청은 검색과 다운로드가 끝난 상태를 가정하므로 실제 웹 응답 대기가 빠져 있다.

`first_event_s`는 스트림에서 처음 나온 추론, 본문 조각 또는 도구 호출의 시각이다. `first_visible_s`는 공백을 뺀 첫 본문 조각이 도착한 시각이다. 도구 호출만 있거나 토큰 한도까지 추론만 한 응답에는 첫 본문 시각이 없다. `elapsed_s`는 요청부터 스트림 종료까지다. `pp`는 캐시를 뺀 입력 토큰 수를 엔진의 프리필 시간으로 나눈 값이다. `stream_tg`는 첫 토큰 하나를 제외한 생성 토큰 수를 첫 이벤트부터 종료까지 걸린 시간으로 나눈 추정치다. 생성 속도 비교에는 출력 길이를 320토큰으로 맞춘 요청을 쓴다.

`ok`는 확인 코드, 연산, 도구 인자, 자료 내 일부 수치 같은 제한된 검사 결과이며 검사하지 않은 사례는 비워 둔다. 글의 정확성이나 전반적인 품질 평가는 별도 작업이다. 재현용 세션 날짜와 시간대는 최초 측정일인 2026년 12월 16일과 한국 표준시로 고정한다. 다른 버전의 Talk에서 도구 목록 등이 달라지면 과거 요청과 해시가 달라질 수 있다. 새로 측정할 때는 두 모델에서 같은 요청 파일을 사용한다.

### 모델이 도구 사용 순서를 고르는 뉴스 요약

각 모델의 전용 서버에서 다음을 실행한다. 셸 변수 `engine`은 각각 `fp`와 `ex`를 사용한다.

```bash
python3 -B tool_timing.py "$work/$engine.chain" --fixture "$work/fixtures/success"
python3 -B test_timing.py
```

`tool_timing.py`는 3개의 시작 요청을 만든다. 각 요청에는 기존 도구 정의를 유지한다. 검색과 기사 열기는 두 가상 기사에만 연결하며 모델이 제시한 외부 주소에 접속하지 않는다. 검색어와 도구 인자는 모델이 생성한다. 검색 결과로 돌려주는 기사 목록과 두 원문은 동일하다. 모델이 다른 도구를 호출하면 오류를 돌려준다. 시험 클라이언트는 8회 호출, 한 번에 최대 2,048토큰에서 검사를 중단하며 완료 여부와 검색 횟수, 읽은 기사 수, 주요 수치의 포함 여부를 기록한다. 이 상한은 실험에만 적용된다.

각 회차의 첫 입력 해시만 양쪽에서 직접 비교한다. 이후 입력에는 모델이 생성한 검색어와 도구 호출이 포함된다. `final_first_s`는 마지막 모델 응답에서 공백을 제외한 첫 글자가 도착한 시각이다. 각 요청의 `first_event_s`에는 추론이나 도구 요청이 포함될 수 있다. 재생이 끝나면 위의 `compare_timing.py`로 `.chain` 파일과 정적 시험 결과를 함께 검증할 수 있다.
