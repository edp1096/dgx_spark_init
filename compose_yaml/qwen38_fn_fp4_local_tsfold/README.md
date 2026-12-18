# Qwen 3.8 Flash-Next FP4-Local · TensorFold

Native CUDA · TP1 · FP8 KV / 1M · MTP 4 · Korean-expanded draft vocabulary · default 2K prefill.

```sh
docker compose up -d --build
docker compose logs -f runtime
```

Uses the existing Huihui weights read-only. Supports vision, tools, JSON schema and Thinking off/Medium. Talk has its own embedded Compose and build files.

The structured-output bridge imports XGrammar 0.2.8 from `/opt/tf-structure`. Its compiler has a 256 MiB cache budget per tokenizer. This budget covers cached grammars, while active requests and temporary allocations use additional memory.

To test the bridge's Python module without loading the model weights, run this from the recipe directory after building the image.

```sh
model="${SPARKTALK_HF_CACHE:-$HOME/.cache/huggingface}/edp1096/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local"
docker run --rm --pull never --network none --memory 1350m --memory-swap 1350m \
    -e NVIDIA_VISIBLE_DEVICES=void -e PYTHONPATH=/opt/tf-structure -e OMP_NUM_THREADS=1 \
    -v "$model:/model:ro" -v "$PWD/test_structure.py:/unit/test_structure.py:ro" \
    --entrypoint python3 local/sparktalk-qwen38-fp4-tensorfold:db281878-ko2-xgr028 \
    -B /unit/test_structure.py -v
```

Sampler defaults follow the checkpoint's `generation_config.json`: `top_k=20`, `top_p=0.95`.

Source: [TensorFold](https://github.com/ashhart/TensorFold/tree/db281878ddb836fd0df510d8771ecb7e0fe47d26), [recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold), [Talk verification](../../util/talk/docs/qwen38-fp4-talk-sampler-fix-20261022.json).
