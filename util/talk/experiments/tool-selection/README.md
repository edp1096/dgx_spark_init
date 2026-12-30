# 도구 선별 비교

실제 대화 DB와 분리된 빈 세션으로 요청 본문을 만든다. 저장 위치에는 시스템 지시문과 설정이 들어간다. 개인 전용 임시 디렉터리를 사용하고 저장소에 넣지 않는다. 아래 예시는 util/talk에서 로컬 Qwen EXL3이 실행 중일 때 사용한다.

```bash
umask 077
capture=$(mktemp -d)
cp dist/sparktalk.yaml "$capture/settings.yaml"
SPARKTALK_ROUTE_CAPTURE="$capture" SPARKTALK_ROUTE_BUNDLE=qwen38fn_exl3 \
  go test ./internal/server -count=1 -run '^TestSelectionCapture$'
python3 experiments/tool-selection/replay.py "$capture" --port 18002 --repeat 5 > "$capture/alternating.jsonl"
python3 experiments/tool-selection/replay.py "$capture" --port 18002 --blocked --repeat 3 > "$capture/blocked.jsonl"
python3 experiments/tool-selection/summary.py < "$capture/alternating.jsonl"
python3 experiments/tool-selection/summary.py < "$capture/blocked.jsonl"
```

Qwen EXL3는 qwen38fn_exl3와 18002, DeepSeek는 ds41과 8010을 사용한다. 모델마다 별도 디렉터리를 쓴다. 캡처는 실제 설정의 임베딩 서버를 호출할 수 있다. 재생은 127.0.0.1의 지정한 포트에서 첫 응답만 받는다. 웹 검색이나 생성 도구는 실행하지 않는다. 본문에는 추론 OFF, 온도 0, 최대 96토큰과 일반 SSE 스트리밍을 적용한다. DeepSeek의 Talk 전용 토큰 스트림 확장은 이 실험에서 사용하지 않는다.

교차 시험의 i=0은 접두부에 실험 표식을 붙인 별도 표본이다. 캐시 초기화를 보장하지 않으며 서버가 적중량을 반환하지 않으면 미확인으로 둔다. 이후에는 같은 사례를 모드별로 교차 재생한다. 연속 시험은 한 사례의 한 모드를 연달아 호출한다. 첫 요청도 포함하므로 적중량을 확인한다. 주제 전환 시험은 --blocked 대신 --rotate --repeat 2를 사용한다. 모드를 고정한 채 인사·번역·뉴스를 순환한다. 시간 단위는 초다. first는 첫 내용·추론·도구 조각까지, visible은 첫 텍스트까지, total은 첫 응답 스트림 종료까지다. 도구 결과를 반영한 최종 답변까지의 시간은 별도 측정이 필요하다. 실패 건수와 종료 사유는 outcomes에서 확인한다.

캡처와 통계를 확인한 후 임시 설정과 본문은 삭제한다. 통계 파일에는 요청·답변 원문을 남기지 않는다.

## Qwen EXL3 · DeepSeek 복합 요청

`SPARKTALK_ROUTE_BUNDLE`에 실행 중인 `qwen38fn_exl3` 또는 `ds41`을 지정해 위 캡처를 다시 만든다. 각각 기본 포트는 18002와 8010이다.
`replay.py`에 `--extended --repeat 3`을 추가하면 검색과 코드 프로젝트, 검색과 엑셀 작성, 검색 금지 번역까지 6개 사례를 전체·선별 방식으로 3회씩 교차한다.
이때 첫 실행도 통계에 포함하고 별도 표식 없이 최대 140토큰을 생성한다. 첫 호출의 도구명과 종료 상태를 확인하며 도구를 실행하지 않는다.

## KV 캐시 비교

변경 전후에 각각 같은 설정으로 캡처한다. 실험 중 모델을 함께 사용하면 캐시가 달라질 수 있다.
`--kv-cycle`은 일반 대화, 번역, 뉴스, 스포츠, 검색·코딩, 검색·엑셀, 검색 금지 번역 순으로 선별 모드만 재생한다. 시험 전체에 같은 표시를 붙인다. 런타임을 재시작하지 않고 두 조건을 대조할 때에는 같은 길이의 다른 표시를 사용한다.

```bash
python3 experiments/tool-selection/replay.py "$capture" --port 18002 --kv-cycle q1 --repeat 2 > "$capture/kv.jsonl"
python3 experiments/tool-selection/cache_stats.py < "$capture/kv.jsonl"
```

DeepSeek는 포트 8010과 반복 3회를 사용했다. hit는 재사용 토큰이 1개 이상인 요청 수다. weighted_ratio는 캐시 수치가 보고된 요청의 재사용 토큰 합계를 입력 토큰 합계로 나눈 값이다. 캐시 수치가 없으면 unknown으로 분류한다.
