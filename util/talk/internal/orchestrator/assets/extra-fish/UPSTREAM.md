# Fish Drama 3 · Rust Q4

- [drama-rs 0.3.2](https://github.com/apiplant/drama-rs/tree/3dd8d74dc23c5d361820dbf690a74ae44b9a13d2) is built with Cargo.lock for SM121. The image includes the upstream Apache-2.0 license.
- [apiplant/drama-q4](https://huggingface.co/apiplant/drama-q4/tree/1fce9bd21d46a0311294aebfad19f994df90902f) uses a separate [model license](https://huggingface.co/apiplant/drama-q4/blob/1fce9bd21d46a0311294aebfad19f994df90902f/LICENSE). Weights stay in the host Hugging Face cache.
- The adapter exposes port 8726 on host loopback. Rust listens on container loopback at 8794. Keep the latter private. The adapter serializes voice registration and synthesis and validates reference hashes before loading audio.
- The former Omni configuration and Hadamard8 patches are preserved for comparison with image 0.4.0. The Rust image does not load them.

Voice catalog: `voices/catalog.json` contains nine synthetic Qwen3-TTS 0.6B
CustomVoice references, their exact transcripts and SHA256 hashes. Sohee and
Uncle Fu retain their original reference bytes. The other seven references are
selected from locally generated candidates after duration, clipping and Korean
ASR checks. Fish registers the WAV and its transcript when the reference changes; this is reference conditioning, with no weight updates.
`voices/previews` contains actual Fish synthesis of a shared preview script.
Run `python3 sync_voice_assets.py` after updating the catalog/audio to synchronize
the Shorts build context, then package Talk support assets and rebuild both images.

Native directions: tagged narration is sent as one request, with a maximum of
160 spoken characters per scene. Balanced scopes and brackets are checked before
the batch starts. Untagged narration keeps the existing sentence chunking.
Caption segments and ASR expectations contain spoken words only. Tagged output
keeps native silence and gain; the video worker bypasses loudness normalization
and copies the WAV exactly at the default speed. Explicit global speed changes
still use atempo. Tagged narration is not rewritten to fit a video duration.

The waveform guard rejects cap hits, empty output, and unexpected silent tails
over two seconds before trimming. An explicit terminal [pause] permits its tail.
Internal pauses in tagged speech are preserved. These guards do not classify
emotion or guarantee tag adherence; the video pipeline still checks transcript
coverage. Tagged speech uses cache policy 4 so older split/normalized results
cannot be reused as native delivery.
