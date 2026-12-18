root="$HF_CACHE/tensorfold/deepseek-v41-flash-1214"
[[ ${DSV41_RUNTIME:-mia-yaqa} == mia-yaqa ]] || { echo 'Expected Mia TensorFold' >&2; exit 2; }
engine_cache="${DSV41_CACHE:-$HOME/.cache/dsv41-tensorfold}"
engram="$engine_cache/engram-1589ebaa-r$rank"
case ${DSV41_WEIGHTS:-yaqa} in
 yaqa)
  key="mia-yaqa-$MODEL_VARIANT"
  model="$root/models/yaqa"
  if [[ $MODEL_VARIANT == abliterated ]]; then model="$root/models/yaqa-abliterated"; fi
  assets="$engine_cache/yaqa-assets";;
 micachi-50)
  key=micachi
  if [[ $MODEL_VARIANT == abliterated ]]; then key=micachi-diablo-50; fi
  model="$root/models/$key"
  assets="$engine_cache/micachi-assets";;
 joaosump-50)
  key=joaosump-stock
  if [[ $MODEL_VARIANT == abliterated ]]; then key=joaosump-d50; fi
  model="$root/models/$key"
  assets="$engine_cache/joaosump-assets";;
 *) echo 'Unsupported DeepSeek checkpoint' >&2; exit 2;;
esac
state="$root/state/$key/rank$rank"
prepared="$root/prepared/$key/rank$rank"
cache="$root/cache/$key/rank$rank"

if [[ ${DSV41_PENALTIES:-0} == 1 ]]; then
 [[ ${DSV41_VISION:-1} == 0 || ( ${DSV41_VISION:-1} == 1 && ${DSV41_WEIGHTS:-yaqa} == joaosump-50 ) ]] || { echo 'Penalties require Mia text mode or joaosump vision' >&2; exit 2; }
fi
