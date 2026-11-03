# Document digitizer

Independent PDF extraction with resumable page checkpoints, original page and
region images, recognized LaTeX and equation labels, structured tables, and
portable Markdown/HTML/JSON/ZIP exports. The Talk executable contains the service
build inputs; it does not link Python, OCR models or PyTorch into its binary.

## Default extra service: Unlimited-OCR-2 Q8 on DGX Spark

The managed extra digitizer uses patched llama.cpp, Q8_0 language weights and the
F16 vision projector. SGLang is not used. CUDA compute capability 12.1 / ARM64 is
the qualified deployment target. Python hosts the durable job API and page export;
it does not load a Transformers model in the default profile.

Talk's model preparation installs only the two pinned GGUF files (3.69 GiB total)
and verifies their SHA-256 hashes. The model cache is the sibling
`sparktalk-ocr-gpu` directory beside the configured Hugging Face cache. Direct
Compose deployments can override `SPARKTALK_OCR_CACHE`.

For standalone preparation, run from `util/document_digitizer`:

```sh
docker compose -f compose.gpu.yaml build
docker run --rm --user "$(id -u):$(id -g)" --entrypoint python \
  -v "$HOME/.cache/sparktalk-ocr-gpu:/models" \
  sparktalk-document-digitizer:0.3.0-unlimited-q8 \
  -m document_digitizer.download_models --repo AtomicChat/Unlimited-OCR-2-GGUF --cache /models/hub
docker compose -f compose.gpu.yaml up -d
```

Create the cache/data directories with the intended runtime user's ownership
before invoking standalone Docker. Managed Talk preparation handles these paths.
The service uses a 24 GiB container limit, one job at a time and at least 32 GiB
of available shared host memory at admission. The API is lightweight while idle.
Each job launches a private loopback llama-server, processes one page at a time,
and unloads the model at completion, pause, cancellation or process death. Fixed
16K context, 8192 output tokens and a 300-second per-page deadline bound each
request. Truncation, invalid page markers or malformed coordinates cannot create
successful checkpoints. No extraction request downloads model files.

`--special` preserves table cell/row tokens. The parser handles heading levels,
removes only the terminal generation marker, preserves predicted reading order,
and maps coordinates back to original-page crops. Headings and merged tables
survive Markdown/HTML export and Talk import. Display formulas retain editable
LaTeX and full-width original bands; inline math stays outside translation slots.
Unknown empty regions remain original images instead of disappearing.

Multi-page batching is not enabled by default: qualification demonstrated it,
but page-level jobs give bounded memory, precise retries and independent saved
checkpoints. Existing CPU checkpoints are not silently converted to GPU settings;
resume them with their original runtime or start a new extraction.

## Standalone CPU fallback

Use Python 3.11+ with Tesseract and the source-language data installed. English and
Korean are `eng` and `kor`; the CLI also accepts `en` and `ko`. The service image
includes English, Korean, Japanese, Chinese, French, German and Spanish data.

Install matching CPU PyTorch and torchvision before the package:

```sh
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install './util/document_digitizer[cpu]'
document-digitizer source.pdf output-directory --language en
```

The standalone CPU installation defaults to Tesseract. GPU deployments use the explicit `DIGITIZER_ENGINE=gpu` configuration. `--ocr-engine rapidocr` remains available for
controlled comparisons; it corrupted or omitted body lines in the Inside SPICE
qualification sample. `TESSERACT_CMD` can select a non-system installation.

Repeat the same command to resume. Completed pages and images are verified before
reuse. A different source, page range, schema or extraction setting requires a new
output directory. Only one writer may use a directory. SIGTERM/interrupt preserves
committed pages. Model weights are cached; first use may download missing models.

For a sample, add `--start-page 20 --end-page 20`. Partial ranges explicitly have
`complete_source=false`. Each stdout line is bounded JSON progress metadata; text
is written to disk. `document_digitizer.job.run` also accepts an event callback.

## Talk service

Talk's support-service installer builds `sparktalk-document-digitizer:0.3.0-unlimited-q8` from
embedded package sources. The service defaults to port 8697. External deployments
set `extra.digitizer_endpoint`; managed deployments use the selected service host.

For standalone service execution:

```sh
python -m document_digitizer.service --root ./digitizer-jobs --bind 127.0.0.1 --port 8697
```

Talk's `document_extract` tool and `/api/document-extractions` API start PDF jobs,
return progress links, and support status/pause/resume/cancel. Whole-PDF extraction,
translation and summary requests are routed before normal chat generation. PDF
prompt preparation does not synchronously run OCR. Translation/summary can start
automatically once extraction has produced a verified, complete source snapshot.

Service jobs use per-job owner tokens kept only in Talk's database. Raw uploads
are streamed, source/settings mismatches reject retries, canceled jobs cannot be
resumed, and completed results are immutable. Browser disconnects do not stop
processing. Talk recovers pending jobs after restart; a service restart preserves
page checkpoints and marks interrupted jobs for automatic resume by Talk. User
pauses remain paused. Active workers terminate when their service parent dies.

The CPU service runs at most two extraction processes with a 12 GiB container limit. The DGX Spark GPU profile runs one worker, releases the CUDA process after each job/pause/cancel, and checks shared host memory before admission. Original PDFs are limited to 128 MiB. Talk imports completed bundles
from a temporary file (up to 2 GiB), verifying resources one page at a time instead
of loading the entire ZIP. Existing source text/storage budgets apply; retained
illustrations are limited to 48 MiB and 4096 images. A limit failure leaves the
original extraction ZIP downloadable and never silently truncates the source.

## Artifacts and quality

- `manifest.json`: source SHA-256, settings, coverage and checkpoint hashes.
- `original.pdf`, `assets/`: original PDF and content-addressed PNG page/region images.
- `pages/`: ordered blocks, provenance, original OCR, LaTeX and table cells.
- `document.md`, `document.html`, `document.json`, `document.zip`: portable exports.

HTML preserves original equation images and expandable editable LaTeX without a
CDN. Open HTML with its relative assets from the ZIP. Talk imports formulas outside
translation slots and translates table cells while preserving merged cells.

`extracted` means the selected pages were processed, not that every recognition
result was manually verified. Results remain `needs_review`. The previously
corrupted Inside SPICE page 20 body text was recovered with Tesseract and compared
with the original render; this does not establish error-free OCR on every page.
Original crops remain available, and missing equation labels are explicitly flagged.
Formula crops use an expanded full-width band from the original page; OCR baseline
boxes must not clip fraction numerators or right-margin equation numbers. Numbers
are recognized separately from the right margin. A new immutable revision of an
older extraction can be made without rerunning body OCR:

```sh
python -m document_digitizer.formula_regions old-output new-output
```

CPU baseline qualification included all 195 pages of the scanned Inside SPICE source, digital
Choson sample pages, preservation of equation 4.8, and Talk import of 318,056 text
characters with 222 figure/table/formula images. These are extraction/structure
checks, not a claim that the entire book's OCR or translation was manually proofread.

Run persistence, transport and service lifecycle tests without model dependencies:

```sh
cd util/document_digitizer
python -m unittest discover -s tests -v
```

## Verified Unlimited GPU release

The final `0.3.0-unlimited-q8` image completed the actual 195-page Inside SPICE
PDF in 1166.5 seconds including pause/cancel and crash-restart checks. All 2239
referenced image assets passed hash verification. The output contained 180
heading blocks, 39 tables and 62 formulas. Equation 4.8 retained its LaTeX,
number and original full-width band.

Talk's streaming import retained 325237 text characters, 2766 translation blocks
and 243 illustrations. A separate real Talk-to-extra six-page upload registered
a source_id and preserved headings, merged tables, formulas and images during
translation-slot rendering. This verifies structure; it is not a claim that a
full LLM translation of the book was produced or manually proofread.

Observed GPU process memory peaked at 7679 MiB; sampled cgroup memory peaked at
11.34 GiB. GB10 unified-memory readings overlap and must not be added. The model
process exited after completion. Packaged Python tests (32), relevant Go suites,
embedded asset checks and the Talk executable build passed. See
`benchmarks/dgx_spark/production_acceptance.json` and `comparison.html` for the
machine-readable acceptance and measured candidate comparison. Existing
Talk/model servers were not restarted; live tests used disposable services.
