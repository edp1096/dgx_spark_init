# DeepSeek V4.1 Flash 1214 on two DGX Sparks

Both hosts use the identical ARM64 image pinned in `env.sample`. The head
(`TF_TP_RANK=0`) runs the model server and, when enabled, a supervised vision
encoder on loopback. The worker (`TF_TP_RANK=1`) only runs the follower.
The image contains the BF16 ViT, Aligner and image delimiters. Text weights,
Engram tables, assets, rank secrets and caches stay on their respective hosts.
Set `DSV41_PENALTIES=1` for the patched binaries. The joaosump profile also
supports `DSV41_VISION=1` with penalties. See `deploy/yaqa-sampling` for builds.

Each host uses its own `HF_CACHE/tensorfold/deepseek-v41-flash-1214` directory.
`MODEL_VARIANT=official` reads `models/yaqa`. `MODEL_VARIANT=abliterated` reads
`models/yaqa-abliterated` with its prepared EXL3 overlay, updated index and
`ABLIT_META.json`. The installed Diablo overlay covers layers 10 through 35.
Preserve its existing filename and the checkpoint index to reuse prepared files.

Each host also needs `~/.cache/dsv41-tensorfold/yaqa-assets` and its own
`engram-1589ebaa-r0` or `engram-1589ebaa-r1` in the same parent directory.
`DSV41_CACHE` can override that parent. Keep prepared files, sessions and
calibration separate for each rank and variant. With the environment generated
by Talk, `bash manage.sh validate` checks the installation on both hosts.

## micachi EXL3 2.8bpw

Set `DSV41_WEIGHTS=micachi-50` with the same engine and text profile.
The official variant uses `models/micachi`. The abliterated variant uses
`models/micachi-diablo-50` with the 50% EXL3 overlay and updated index.
Both use `micachi-assets`. Prepared weights, sessions and calibration use
the checkpoint directory name as their key. Omitting the selector retains YAQA.

## joaosump EXL3 2.25bpw

Set `DSV41_WEIGHTS=joaosump-50` for the TP2 text profile. The official and
abliterated variants use `joaosump-stock` and `joaosump-d50` respectively.
Both require `joaosump-assets` and the imported micachi MTP shard. Only the
second variant uses the 6-bit Diablo 50% override.
