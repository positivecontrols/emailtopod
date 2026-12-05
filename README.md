# emailtopod

Turns an email newsletter into a narrated podcast episode, fully on your own machine. It reads the
prose word for word, describes the charts and screenshots, and checks every sentence of the audio
with two independent speech recognizers before it calls the episode done.

Forward an email (`.eml`) in and get a verified MP3 out, under 25 MB, with a review report listing
anything the checks couldn't confirm.

**Status: provided as-is.** It was built for one person's newsletters on one machine (an NVIDIA GB10
"DGX Spark"-class box, aarch64, 128 GB unified memory), so expect to adjust the Docker images and
memory caps for anything else. Issues are welcome, but replies may be slow.

## Built with AI

KJ4PRT wrote the design spec ([SPEC.md](SPEC.md)) with another AI as a portable operating prompt.
[Claude Code](https://claude.com/claude-code) then built this pipeline faithfully to it. KJ4PRT made
the listening calls: voice auditions, A/B tests, and what counts as boilerplate.

## How it works

| stage | module | what it does |
|---|---|---|
| ingest | `ingest.py` | immutable copy of the email, its hash, inline images under safe names |
| blocks | `blocks.py` | ordered text, image and table blocks in reading order |
| figures | `figures.py` | vision LLM describes each figure, then a fact-check and a number gate |
| plan | `plan.py` | include/exclude per block: strictly verbatim, only boilerplate is dropped |
| edits | `pronounce.py` | auditable pronunciation edits ("S&P" → "S and P"), each with its offset |
| script | `script.py` | the narration text, chunked to ≤600 characters |
| render | `render.py` + `services/` | Breeze-TTS-2 speaks each chunk; Whisper and Parakeet transcribe it back; an LLM judges disagreements; retakes |
| master | `master.py` | −19 LUFS WAV master, 128k MP3, compact MP3 < 25 MB |
| verify | `verify.py` | decode, format, duration, loudness, size and hash checks, plus `review/report.md` |
| deliver | `deliver.py` | optional: copy to a folder, run a command, notify over Signal |

Design rules, each learned from a failure:

- **Two different recognizers.** A chunk passes only if Whisper and Parakeet both hear the script.
  Where they share a flag, an LLM judge decides between "equivalent spoken form" and "retake".
- **Every number in a figure description is checked** against what the vision model actually read.
  A figure that can't be described is left out and listed, not guessed at.
- **PDF newsletters are read two ways.** When an email carries one PDF, the PDF is the article. Its
  text comes from PyMuPDF and is cross-checked word by word against poppler's `pdftotext`, which once
  silently turned "story" into "ARE". Quoted social posts are read only when the vision model and
  Tesseract agree word for word.
- **The GPU services won't start on an unmeasured configuration.** `start_gpu_services.sh`
  fingerprints the service code, images, voice and memory caps. It refuses to start unless
  `tests/loadtest.py` has passed for that exact fingerprint, and it waits for free memory instead of
  forcing. An unmeasured change once starved the LLM server on the same machine.

## Setup

Requirements: Docker with the NVIDIA runtime, Python 3.12, `ffmpeg`, `tesseract-ocr`,
`poppler-utils`, and an OpenAI-compatible vision LLM server (it was built against vLLM serving a
Qwen vision model).

1. Python env: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
2. Images: `docker build -t emailtopod-breeze:1 -f docker/breeze/Dockerfile .` and
   `docker build -t emailtopod-nemo:1 -f docker/nemo/Dockerfile .`
3. Models in `models/`: `Breeze-TTS-2`, `whisper-large-v3-turbo`, and
   `parakeet-tdt-0.6b-v3/parakeet-tdt-0.6b-v3.nemo` (all from Hugging Face).
4. Measure once: `.venv/bin/python tests/loadtest.py`. This writes `services/measured/<fingerprint>.json`.
5. Run: `bin/emailtopod run message.eml` (`--until STAGE` stops early, `--no-deliver` skips delivery).

Settings are environment variables, all optional:

| variable | default | |
|---|---|---|
| `EMAILTOPOD_LLM_URL` | `http://127.0.0.1:8000/v1/chat/completions` | vision LLM |
| `EMAILTOPOD_LLM_MODEL` | `local-vision-model` | served model name |
| `EMAILTOPOD_EPISODES` | `~/emailtopod-episodes` | one folder per episode |
| `EMAILTOPOD_DELIVER_DIR` | unset | copy finished MP3s here (never overwrites) |
| `EMAILTOPOD_DELIVER_CMD` | unset | run with the MP3 path as its argument |
| `EMAILTOPOD_SIGNAL_TO` | unset | Signal number or `group:<id>`; unset = no Signal |
| `EMAILTOPOD_SIGNAL_RPC` | `http://127.0.0.1:8080/api/v1/rpc` | signal-cli JSON-RPC daemon |
| `EMAILTOPOD_PROFILES` | unset | PDF-newsletter profiles, see `examples/` |
| `EMAILTOPOD_VOICE` | `voice/british-male-a-trim17` | narrator voice folder |
| `EMAILTOPOD_PAUSE_UNITS` | unset | systemd units to pause during a render |
| `EMAILTOPOD_QUEUE` | `~/emailtopod-queue` | for `emailtopod.worker` (queue mode) |

**Voices.** The included narrator is a *designed* voice: Breeze-TTS-2 generated it from a text
description (`instruction.txt`). It isn't a clone of anyone. Breeze can also clone a voice from a
reference clip. Only clone a voice you have the right to use.

## What has been tested

On the original machine, autumn 2026: 27 real episodes from forwarded email newsletters and
PDF-attachment newsletters, most delivered automatically by a mail-watcher queue. `tests/test_gates.py`
(28 tests) covers the gates: plan validation, pronunciation edits, chunking, ASR comparison, master
and size rules, PDF roles, post cross-checks, and delivery.

**This published copy** passes those tests, but it hasn't rendered a full episode. Delivery and
Signal became settings instead of the original's fixed paths, and a test that used a paid newsletter
was removed.

## License

Public domain, under the [Unlicense](LICENSE), except `vendor/breeze-tts/` (Apache 2.0, upstream
commit in `vendor/breeze-tts/UPSTREAM_COMMIT`) and the models you download.
