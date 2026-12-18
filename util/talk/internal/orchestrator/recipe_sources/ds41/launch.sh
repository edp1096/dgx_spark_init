#!/usr/bin/env bash
# MiaAI-Lab 209f3908, with Talk managing both ranks and their shared secret.
set -euo pipefail
rank=${1:?rank required}
source paths.sh
set -a
source profile.env
case ${MTP_TOKENS:-auto} in
 auto) TF_DSV41_DEPTH=cost; TF_DSV41_DRAFT_DEPTH=5;;
 [1-5]) TF_DSV41_DEPTH=static; TF_DSV41_DRAFT_DEPTH=$MTP_TOKENS;;
 *) echo 'MTP_TOKENS must be auto or 1..5' >&2; exit 2;;
esac
set +a
rope_rows=$(od -An -t u4 -j 8 -N 4 "$assets/rope.bin" | tr -d ' ')
(( rope_rows >= TF_DSV41_CONTEXT + 2048 )) || { echo 'rope.bin too short' >&2; exit 2; }
mkdir -p "$prepared" "$state/sessions" "$cache"
[[ -s rank-secret ]]
if [[ $rank == 0 ]]; then
 container="$HEAD_CONTAINER"; iface="$HEAD_NCCL_IF"; hca="$HEAD_NCCL_HCA"
else
 container="$WORKER_CONTAINER"; iface="$WORKER_NCCL_IF"; hca="$WORKER_NCCL_HCA"
fi
args=(docker run -d --init --name "$container" --gpus all --ipc=host --network host
 --device /dev/infiniband --ulimit memlock=-1 --ulimit stack=67108864 --cap-add IPC_LOCK
 --security-opt "seccomp=$PWD/seccomp-io-uring.json"
 --label sparktalk.recipe=ds41-tensorfold --label "sparktalk.variant=$MODEL_VARIANT"
 -v "$model:/model:ro" -v "$engram:/engram:ro" -v "$assets:/assets:ro"
 -v "$prepared:/prepared" -v "$state/sessions:/sessions" -v "$cache:/cache"
 -v "$PWD/rank-secret:/run/secrets/rank-secret:ro" -e TF_RANK_SECRET_FILE=/run/secrets/rank-secret)
while IFS='=' read -r key value; do
 if [[ ${DSV41_VISION:-1} == 0 ]]; then
  [[ $key == TF_DSV41_VISION_* ]] && continue
  if [[ $key == TF_DSV41_IMAGES ]]; then value=0; fi
 fi
 [[ $key == [A-Z]* ]] && args+=(-e "$key=$value")
done < profile.env
args+=(-e TF_DSV41_SESSION_SLOTS=1)
args+=(-e "TF_DSV41_DEPTH=$TF_DSV41_DEPTH" -e "TF_DSV41_DRAFT_DEPTH=$TF_DSV41_DRAFT_DEPTH")
args+=(
 -e "DSV41_PENALTIES=${DSV41_PENALTIES:-0}" -e "TF_TP_RANK=$rank" -e TF_TP_DEVICE=0 -e "TF_TP_MASTER=$HEAD_RAIL_IP" -e "TF_TP_PORT=$MASTER_PORT"
 -e "TF_TP_ROCE_HCA=$hca" -e "NCCL_IB_HCA=$hca" -e "NCCL_SOCKET_IFNAME=$iface" -e NCCL_IB_GID_INDEX=3 "$DSV41_IMAGE"
 python3 -B /opt/sparktalk/rank.py)
if [[ $rank == 0 ]]; then
 args+=(--host "${VLLM_HOST:-0.0.0.0}" --port "$API_PORT"
  --parallel "$TF_DSV41_SLOTS" --context "$TF_DSV41_CONTEXT" --name "$SERVED_MODEL_NAME" --max-tokens 32768)
fi
exec "${args[@]}"
