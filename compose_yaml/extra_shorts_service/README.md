Ask Talk to make a short. Progress and the finished MP4 appear in the same conversation. Ask in chat to check, stop or retry a job; no separate screen is needed.

720×1280, 24fps. Model-authored layouts, Fish narration, timed captions and HyperFrames composition. New shorts include a generated instrumental score by default. Ask for “배경음악 없이” or “no BGM” to disable it. Visual options include generated images and video, declarative Manim, Lottie, and SVG. Jobs survive browser disconnects and worker restarts; canceled or failed jobs can resume. Publishing is not included.

Ask for “나레이션 없이 자막과 음악만” or set `narration_enabled` to `false` on the project. Use the usual `scenes[].narration` text or its `caption` alias. The worker displays it without speech synthesis, voice checks or transcription. A line break stays within a caption when space allows. A blank line starts a new caption. Reading time is allocated in whole frames with a 1.25 second minimum per caption and up to ten non-space characters per second. If the captions cannot fit, the worker asks the author to shorten the text before generating media. Explicit scripts fail validation instead of being truncated.

With narration off, the score plays on its own without voice ducking. Set `bgm` to `false` as well for a silent MP4 with no audio track. Revisions keep the original audio preferences unless changed explicitly.

Source: [HyperFrames](https://github.com/heygen-com/hyperframes), [Manim](https://github.com/ManimCommunity/manim), [Lottie](https://github.com/airbnb/lottie-web), [Drama3](https://huggingface.co/fishaudio/drama-3).
Fish commercial use follows its [Community License](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE), including its revenue threshold and hosted-service terms. Built with Fish Audio.

The studio now uses an editable production plan and model-authored CSS, HTML/SVG overlays and GSAP. `shorts_assets` searches/imports free LottieFiles source pages with license metadata, or stores original Lottie/SVG. `shorts_templates` stores and inspects actual template code. `shorts_project` exposes capabilities, drafts, revisions, previews and rendering. Revisions preserve prior jobs and can reuse matching media and speech. All assets and templates belong to a conversation.

The worker checks the 24 fps timeline and measures the mixed narration before transcription. This includes quiet edges of adjacent recordings, scene spacing and silent cards. For a fixed duration it first tries bounded, pitch-preserving tempo adjustments (0.8–1.2×) from the original WAV files. Only a take that meets both the duration and silence limits is kept. Captions follow its measured segment times. Revisions copy both original and processed audio. If the recording still cannot fit, the local model may rewrite the narration for up to three synthesis rounds in total. Verbatim scripts, explicit delivery tags and voice-only revisions retain their words. Transcription results are reused only for identical, previously approved WAV files. Music is mixed after checking the narration-only track.

When a browser audit finds only headline or caption placement errors, the worker uses the measured text boxes to reposition them, then repeats lint and browser checks before visual review. This repair keeps the original font sizes and text. Voice-only revisions always retain the original layout. For animated opening titles, the browser checks the early reveal and sends a later frame from the same title interval to the local vision model. The measurements, literal captions and timestamps correspond to the exact frames under review. When the reviewer flags opening contrast or obstruction, the worker can separate the opening media from the measured title and captions and extend the image colors behind them. The new composition must pass browser and vision review again.

A short uses one narration reference by default. The worker checks reference hashes, then sends the reference and complete isolated vocal track through one local diarization pass. It retries mismatched scenes up to twice, checks the new timeline again and stops before rendering on persistent mismatch. Speaker labels are estimates. Explicit requests for multiple narrators can alternate two to four distinct built-in voices across spoken scenes. A voice-only revision preserves the soundtrack settings and reuses a verified score when its model and timing match.

For quotation shorts, Talk searches for public records, checks the text against the retrieved pages and separately reviews the surrounding attribution. The server supplies verified wording, source URLs, page titles and content hashes in `verified_quotes`. The creative model receives only speaker names and quote markers with their original text. Attribution remains probabilistic. If the speaker or wording cannot be established, the chat reports the problem before queuing a render. Script fitting can adjust commentary while preserving the quote. Dates, page titles and URLs used as references belong in `sources.json` and the attached chat message. They are excluded from the narration and composition.

Each generated video shot plays once. Use `cutaways` on a scene to specify complementary image or video prompts before or after its main shot. The worker compares the real source duration with the measured speech timeline, adds fresh shots for uncovered time and records frame ranges in `timing.json`. It reuses the raw source from older looped edits.

New projects use ACE-Music V1 Flash for an instrumental score. Set `bgm: false` to skip music generation. The first request asks for the video length rounded up to a whole second, with a natural cadence on the final beat. If a take is too short, ends early or has long gaps, the worker tries up to two new seeds with one or two extra seconds, capped at 120 seconds. If no take passes, rendering stops. The worker never loops the score or fills a short recording with silence.

The original stereo PCM16 WAV stays at 48 kHz. When a take is longer than the video, the worker first checks the continuous excerpt ending at the final sample to preserve the recorded ending. If that excerpt fails the activity check, the worker checks the opening excerpt. The mix copy has short fades and ducks under narration. Caption-only videos retain both channels without ducking. The worker records request details, seed, model revision, checksums and activity measurements in `music.json`. Revisions can reuse matching verified files. Additive keys and pads remain available by explicit request. See the [music runtime](../music_studio/README.md).

Before rendering, Chromium audits actual caption bounds, font size, wrapping, timing, loaded media and selected decorations. The local vision model reviews preview frames, and the designer receives failures for repair. `quality.json` records applied settings and measured verification; `sources.json` preserves provenance. Caption phrase timing is proportional within synthesized sentence segments, not forced word alignment. A preview is not marked as a completed video.

Manim scenes accept `manim.background` and up to 50 `manim.objects`. Objects support `type` (text/circle/rect/bar/line/arrow/polygon), position, dimensions, colors, fill, text/font size, start/duration, and fade/write/draw/grow animations. Line/arrow use `from`/`to`; polygon uses `vertices`. This declarative path complements freeform SVG/GSAP authoring.

HyperFrames can extract several videos concurrently even when browser capture uses one worker. Each render uses a private FFmpeg launcher with a two-CPU auto-sizing budget and one thread per filter graph. This leaves the container's CPU and process limits unchanged. Newly looped videos have a maximum keyframe interval of one second.

Run `python3 -m unittest discover -v` in the worker image to check narration fitting, transcription caching, browser layout and the remaining production stages.

Photo-to-video productions use the same durable worker, through `clip_produce` and
`clip_manage` in Talk. A source photo and a natural-language brief are enough:
an intent-routing step distinguishes fresh execution, new versions, status,
cancel/resume and non-video questions from the latest user instruction and actual
job records. It validates the quoted instruction and source IDs before invoking
the production tool. Terminal status text comes from the saved job and delivery
receipt, so an old failure cannot be narrated as a new attempt without execution.
the local model plans an edit and motion, Qwen edits the actual source, a vision
review compares the full images and enlarged regions, and H3 animates the accepted
image. The output is one 124-frame, 24fps clip; 480p and 720p are pixel budgets that
preserve the input aspect ratio. This path does not edit an existing video or
perform face/person swaps.

`clip_pipeline.py` separates image defects from defects introduced during motion.
A single localized image defect uses a bounded inpaint region and verifies every
RGB pixel outside the mask. Repeated local failure switches back to the original
source. Video reviews inspect six timestamped frames and five adjacent 24fps
frames near the strongest sampled visual change, with focused crops for uncertain
findings. These are sampled visual checks, not exhaustive frame or audio review.
Before regenerating a failed video, the local model rewrites the motion instruction
from the accepted image and failed frames. It describes the desired motion and
stable scene rather than repeatedly appending names of unwanted artifacts.
Each image/video stage allows an initial generation plus two quality repairs.
An exhausted budget cannot be reset with retry, and failed results are not attached.

Production state lives in `clip_jobs` and `_clips/<id>/`: source hashes, original
user wording, the model plan, seeds, generation receipts, reviews and accepted
artifacts survive interruption. Completed steps are reused on retry. Brief network
outages use bounded reconnection retries with the same generation request. Cancel
wins a race with completion; a stopped task cannot be restarted by the same tool
loop. A new explicit resume instruction is required. The final MP4 is attached
once, and `report.json` records actual dimensions, duration, audio presence, input
lineage, review evidence and repair history. Intermediate candidates stay in the
production directory.

Talk exposes `/api/clip-production` for admission/listing and
`/api/clip-production/<id>` for status, `cancel`, `retry` and final files. The
internal worker API is `/v1/clips`; it shares one processing queue and memory
accounting with the shorts service. Tests:
`python3 -m unittest discover -v`.

Voice catalog and chat selection
-------------------------------
`shorts_voices` lists nine installed voices with cached Fish WAV previews, previews
one, selects a conversation default, or applies a voice to an existing video.
Selection is stored in SQLite and snapshotted into each new project; explicit
`voice_preset` takes precedence. Applying to an existing video creates a new job,
keeps the script/media/music/design, and changes the voice without training.
Voice-only changes first fit playback pace within 0.8–1.2× using the saved raw
synthesis, without another Fish call. If the unchanged script still cannot fit
the requested duration, it fails explicitly
rather than silently rewriting it. The original job remains intact.
The canonical catalog, synthetic references and Fish previews live in
`../fish_drama3/voices`; `sync_voice_assets.py` copies them into this build context.
Speech receipts verify the requested voice ID and reference SHA256. Unchanged
Sohee/Uncle Fu references preserve their existing speech cache keys.
For voice-only revisions, the original artwork is immutable, including when a
saved template has since changed. An approved source visual review is reused
only when artwork and visual content match; the new output still receives a
fresh browser check of layout, media and caption timing. Opening-title opacity
exits are allowed only in the last 20% of their interval (at most 0.5 seconds),
with separate steady-state visibility checks. Headline color is measured from
the actual text spans rather than an inherited container color.


User reference voices and standalone audio
-----------------------------------------
Talk accepts uploaded audio or a direct media URL as a reference. Ask to register
it with a name for persistent use across local conversations, or request a temporary
voice for the current conversation. This conditions Fish on a reference; it does
not train model weights. Help and capability questions create no generation job.

The decoder probes the actual audio stream, including WAV, MP3, FLAC, Ogg,
M4A/AAC/ALAC, WebM, AIFF, WMA, AMR and CAF inputs. Invalid or unsupported streams
return an error. Uploads are limited to 512 MiB; automatic analysis supports two hours. Longer
inputs require a selected range. Ambiguous tracks or channels require selection. CPU VAD proposes up to three contiguous references of
at most 15 seconds. Less than one second of detected speech requires more input;
one to five seconds carries a quality warning. References are not padded, repeated
or stitched. Candidate audio, source times and recognized text are reviewable in
chat. A candidate, time range, channel or transcript can be corrected in a follow-up.
Speaker analysis reports uncertainty when unavailable.

`voice_tools` prepares references, generates standalone WAV, lists/inspects voices,
and renames, promotes or deletes them. Overall delivery belongs in `instructions`;
inline Fish tags remain in the exact spoken text. Output validation checks ASR
coverage and allows two synthesis attempts; it does not prove voice identity or
emotional fidelity. Failed validation is reported instead of claiming success.
Completed registration attaches the selected reference and generated preview.

Voice IDs are stable and reference revisions immutable. Each generation pins the
reference revision and hashes. Persistent registrations survive service restarts.
Temporary voices are visible only in their owning conversation and expire after
24 hours, with active jobs protected; they cannot become a conversation default
until promoted. Cleanup retains provenance and chat attachments. Deleting a voice
prevents new selection while preserving historical pinned video revisions.
Applying a custom voice to an existing short creates a new version.

`/api/voices` and `/api/voices/jobs` expose the conversation-scoped operations.
The worker persists jobs in SQLite, resumes interrupted work, and publishes each
result version once. Source analysis, Fish generation and output transcription
use sequential managed workloads. The main chat model remains resident.

Additional tests: `python3 -m unittest test_user_voices test_voices`.

Registration previews keep the greeting and following sentence in one bounded
Fish request, using the original text without an added performance tag. This
avoids synthesizing a very short greeting in an independent context. The optional
`continuous` generation flag supports up to 160 spoken characters; existing
sentence splitting remains the default for ordinary untagged generation.
The continuous setting is included in checkpoint identity, so a previously split
preview is not silently reused after this change. Existing library revisions and
chat attachments remain immutable.
