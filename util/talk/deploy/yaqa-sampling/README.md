# DeepSeek 1214 TensorFold common image

## Install on both Sparks

With GHCR read access, run these commands on each host from this directory.
Talk checks the local image ID against the pinned manifest before launch.

```bash
(
  set -eu
  source ../../internal/orchestrator/recipe_sources/ds41/env.sample
  docker pull "$DSV41_IMAGE"
  test "$(docker image inspect --format '{{.Id}}' "$DSV41_IMAGE")" = "$DSV41_IMAGE_ID"
)
```

The image includes the BF16 ViT and aligner. Keep the text model, Engram,
MTP, prepared weights and rank secret on the hosts.

## Build from source

Use the pinned [TensorFold source](https://github.com/ashhart/TensorFold/tree/83b5b7f186570f74066f31454b43f499d54a8628)
and [Mia recipe](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/209f390852dc6b828767535744856bc5873f0e8c).
This is a private downstream patch on top of Mia patches 0001 through 0074.
Use git checkouts containing those revisions, the Mia ARM64 image pinned
in `build.sh`, Docker, Bash, GNU tar and a new work directory.
The script checks the base tree, applies 0075 to a private clone, builds
the server and follower, and runs `image.sh` to package them.

`./build.sh /path/to/TensorFold /path/to/mia /path/to/work`

Use `DSV41_VISION_SOURCE` to select the verified local 1214 checkpoint
(default `~/.cache/huggingface/tensorfold/deepseek-v41-flash-1214/models/joaosump-d50`).
The image builder copies the 266 BF16 vision tensors and verifies their packed
SHA-256. It includes no text weights, sessions or credentials.

Run `./publish-image.sh tensorfold-dsv41:common-<hash>` with the tag printed by
`image.sh`. This creates a labelled local tag without pushing. Use the same
versioned GHCR tag and manifest digest on both machines. The recipe pins them
in [env.sample](../../internal/orchestrator/recipe_sources/ds41/env.sample).
Run `go run ./cmd/package-recipes` in the Talk directory after a pin change.
Once the image has passed the TP2 text and vision tests, publish the versioned
tag with `docker push`. Verify the remote digest before promoting to `latest`.

The NVIDIA entrypoint starts `/opt/sparktalk/rank.py`. Rank 1 executes the
follower. Rank 0 starts the encoder on loopback when vision is enabled, waits
for its ready signal and launches the server. If either child exits, the
supervisor stops the other child and exits. The previous standalone encoder
must be stopped before the first upgrade. The combined container has no
separate memory limit for its encoder.
