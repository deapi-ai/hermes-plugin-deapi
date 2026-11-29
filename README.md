# deAPI for Hermes Agent

Image, video, speech and transcription backends for
[Hermes Agent](https://github.com/NousResearch/hermes-agent) on [deAPI](https://deapi.ai), a GPU
inference API for open models (FLUX.2 Klein, Z-Image, Qwen Image Edit, LTX-2.5, Kokoro, Whisper,
…) plus partner-served ones.

One plugin, five backends, all named `deapi`:

| Hermes tool | What it does | deAPI endpoint |
|---|---|---|
| `image_generate` | text-to-image | `POST /api/v2/images/generations` |
| `image_generate` with `image_url` | image editing (the image and any references are uploaded) | `POST /api/v2/images/edits` |
| `video_generate` | text-to-video | `POST /api/v2/videos/generations` |
| `video_generate` with `image_url` | image-to-video (the image is the first frame) | `POST /api/v2/videos/animations` |
| `text_to_speech` (`tts.provider: deapi`) | speech with preset voices | `POST /api/v2/audio/speech` |
| `web_search` (`web.backend: deapi`) | web search | `POST /api/v2/web/search` |
| `web_extract` (`web.backend: deapi`) | page contents | `POST /api/v2/web/contents` |
| speech-to-text (`stt.provider: deapi`) | transcription of voice messages and voice mode | `POST /api/v2/audio/transcriptions` (fast transcription, opt-in: `POST /api/v2/audio/transcriptions/sync`) |

Every deAPI generation is an asynchronous job: the plugin submits it, polls
`GET /api/v2/jobs/{request_id}` until it is done, then saves the result: images and videos under
`$HERMES_HOME/cache/generated/` with Hermes's own helpers (result URLs expire), speech to the
file Hermes asks for. A transcript comes back inside the job, or, with fast transcription
switched on, in the response itself.

deAPI's chat models (DeepSeek, Qwen, Kimi, GLM, Seed, GPT-6 Luna, Hunyuan) are a separate plugin
in this repository, [`deapi-provider`](deapi-provider/README.md): a Hermes model provider on
deAPI's OpenAI-compatible API (installation below and in its README).

## Install

> Upgrading from 0.2? The old `deapi-image` and `deapi-video` plugins are now one plugin,
> `deapi`. Remove the old ones first: `hermes plugins remove deapi-image` and
> `hermes plugins remove deapi-video`.

```bash
hermes plugins install deapi --enable
```

Hermes 0.22.0 to 0.23.0 cannot read the current online catalog (it outgrew their size limit) and
only know the entries they shipped with. If the installer says `deapi` is not in the catalog,
install from GitHub: `hermes plugins install deapi-ai/hermes-plugin-deapi --enable`. The chat
plugin installs the same way: `hermes plugins install deapi-provider --enable`, or
`hermes plugins install "https://github.com/deapi-ai/hermes-plugin-deapi#deapi-provider" --enable`.

Create an API key at [app.deapi.ai/settings/api-keys](https://app.deapi.ai/settings/api-keys) and give it to Hermes as
`DEAPI_API_KEY` (the install prompt asks for it, or add it to the `.env` of your Hermes home).
Then pick the backend:

```bash
hermes tools    # Image Generation → deAPI, Video Generation → deAPI, Text-to-Speech → deAPI
```

or in `config.yaml` (speech-to-text is set here):

```yaml
image_gen:
  provider: deapi
video_gen:
  provider: deapi
tts:
  provider: deapi
stt:
  provider: deapi
```

Each backend is used only where you select it, so you can take, say, just speech-to-text from
deAPI and keep your other providers.

## Models

Models come from `GET /api/v2/models` for your key, so the list always matches your plan and
new models show up without an update. The picker in `hermes tools` shows them; own-fleet models
are listed first, partner-served models (billed at the partner's price) after.

Which model a call uses:

- **Image**: `image_gen.model` when it is a deAPI model id → `image_gen.deapi.model` → the
  first own-fleet text-to-image model matching FLUX.2 Klein, then FLUX. An edit request with a
  text-only model uses an editing model from the catalog instead and says so in the result's
  `note`.
- **Video**: `video_gen.model` → `video_gen.deapi.model` → the first own-fleet LTX model.

A model id that is not in your catalog is never sent: the plugin falls back to the automatic
choice and explains it in `note`.

```yaml
image_gen:
  provider: deapi
  deapi:
    model: Flux1schnell   # optional; any id from `hermes tools` or GET /api/v2/models
    timeout: 300          # optional, seconds to wait for a job (default 300)
video_gen:
  provider: deapi
  deapi:
    model: Ltx2_5_22B_Dist_INT8
    timeout: 900          # default 900
```

## Speech (`text_to_speech`)

The speech backend offers the models of your plan that have preset voices (Kokoro, Chatterbox,
Qwen3-TTS CustomVoice, …). Voice cloning and voice design models are not offered, because Hermes
passes no reference recording or voice description to a speech backend.

- **Model**: `tts.model` when it is a deAPI model with preset voices → `tts.deapi.model` →
  Kokoro, else the first own-fleet speech model.
- **Voice**: `tts.voice` when the model has it → `tts.deapi.voice` → the model's default voice.
  A voice can be given by id (`af_nova`, `bm_george`) or by name (`nova`, `George`), so OpenAI
  voice names such as `nova`, `echo`, `onyx` and `fable` pick the matching Kokoro voice. A voice
  the model does not have is skipped (Hermes logs it), not sent.
- **Language**: the voice's own language (Kokoro `bf_*` voices speak British English), or
  `tts.deapi.language` (a language id such as `en-gb` or `pl`, or its name) to choose it
  yourself. The voices of each model and language are in `GET /api/v2/models`.
- **Speed**: `tts.speed` or the `speed` the agent asks for, clamped to the model's range
  (Kokoro 0.5–2; most other models speak at 1 only).
- **Format**: deAPI models currently produce MP3. When `tts.output_format` asks for another
  format, the file is written as `.mp3` and Hermes is given that path. For voice bubbles on
  Telegram, WhatsApp, Signal and the like, Hermes converts the MP3 to Opus with `ffmpeg` (when it
  is installed); set `tts.deapi.voice_compatible: false` to always send a regular audio file.
- **Text length**: each model has a character limit per request (Kokoro 10,000, Qwen3-TTS 5,000,
  Chatterbox 2,000). Hermes splits long replies into chunks of 4,000 characters for a plugin
  backend; for a model with a lower limit set `tts.deapi.max_text_length` to it. Chatterbox and
  Qwen3-TTS also need at least 10 characters.

```yaml
tts:
  provider: deapi
  voice: nova                 # optional; shared by all providers
  speed: 1.0                  # optional
  deapi:
    model: Kokoro             # optional; any speech model id from `hermes tools`
    voice: bf_emma            # optional; used when tts.voice is not a voice of the model
    language: en-gb           # optional
    timeout: 180              # optional, seconds to wait for a job (default 180)
    # max_text_length: 2000   # for Chatterbox
    # voice_compatible: false # send audio files instead of voice bubbles
```

Streaming speech (sentence-by-sentence PCM) is not offered: deAPI returns a finished file.

## Transcription (speech-to-text)

With `stt.provider: deapi`, Hermes sends voice messages and voice-mode recordings to deAPI and
gets the text back. The default model is Whisper Large V3 CT2, which follows the language hint.

- **Language**: `stt.deapi.language`, else `stt.language` (`en`, `pl`, `en-US` → `en`). Without
  one, deAPI detects the language.
- **Files**: the formats Hermes passes (OGG/Opus voice notes, MP3, WAV, WebM, FLAC, AAC, M4A,
  MP4), up to 20 MB of audio (50 MB for MP4), uploaded once per recording.
- **Vocabulary prompts** (`stt.prompt`) are not used: deAPI's transcription takes no prompt.
- Silence gives an empty transcript, not an error.

```yaml
stt:
  provider: deapi
  deapi:
    model: WhisperLargeV3Ct2  # optional (default)
    language: pl              # optional
    timeout: 300              # optional, seconds to wait for a job (default 300)
    sync: true                # optional: fast transcription for short clips first (default off)
```

### Fast transcription for short voice messages

With `stt.deapi.sync: true`, each recording first goes to deAPI's fast transcription for short
audio clips (currently up to 60 s; see the [deAPI docs](https://docs.deapi.ai)): one request,
no job to wait for, the text in the response. It suits voice notes and spoken commands. The
model (`FluidSpeechPro`, or `stt.deapi.sync_model`) detects the language itself, so the
language hint is not used there.

Anything fast transcription does not take falls back to the regular transcription above, with
the same upload and a `note` saying why:

- a recording deAPI turns down (too long or too large; deAPI's message states its current
  limit). The next recording tries fast transcription again;
- an account without access to it. Synchronous transcription is in limited availability;
  accounts without access get a 404 or a 422 on `model`. The plugin then skips it for that key
  for an hour.

Other errors (balance, key, rate limit, a dropped connection) are reported as they are and not
retried on the regular transcription, so a recording is never billed twice.

Live dictation (`stt.streaming`) is not offered; recordings are transcribed as files.

## How Hermes's image and video options map to deAPI

deAPI publishes per-model limits (sizes, size grid, pixel budget, frames, fps, steps) and
defaults. The plugin derives every request from the selected model's card:

- **Image size**: `landscape` 3:2, `square` 1:1, `portrait` 2:3 at the model's default long
  side, scaled into its limits and snapped to its size grid.
- **Video size**: the requested aspect ratio with the requested resolution as the short side
  (`720p` 16:9 → 1280×720), scaled down to the model's pixel budget and snapped to its grid.
- **Duration**: frames = seconds × the model's fps, clamped to the model's frame range.
  Without a duration the model's default clip length is used.
- **Steps**: the model's default where the model takes steps. A seed is always sent (random
  unless you give one) and is returned in the result.
- **Negative prompt** (video): sent only to models that support it.

Successful results include `request_id`, the size used, and `cost_usd` (with
`cost_is_estimate`) as reported by deAPI for that job.

## Web search and page contents

With `web.backend: deapi` (or `web.search_backend` / `web.extract_backend` for one of the two),
Hermes's `web_search` and `web_extract` go to deAPI. Both are synchronous: the results are in
the response, with no job to wait for.

```yaml
web:
  backend: deapi
  deapi:
    mode: quick   # optional: quick (faster, cheaper) or balanced (deAPI's default)
```

- **Search** returns ranked links and titles, with the passages most relevant to the query as
  each result's description (they come with the search at no extra charge). The result also
  carries `cost_usd` and `request_id` of the deAPI call; a repeat of the same search that Hermes
  serves from its short-lived cache shows the same values and costs nothing.
- **Extract** returns each page's text. A page deAPI could not read is not charged and comes back
  with an `error` naming its `status` and, when deAPI gives one, its `reason` (for example
  `status: unknown, reason: fetch_failed`). The cost of each call is logged.
- Nothing is used until you select it: a `DEAPI_API_KEY` set for the other backends does not make
  deAPI your web backend.
- Web search is in limited availability; accounts without access get a 404, reported as "not
  available for this account". deAPI's own limits apply and its refusals are passed through,
  with one exception: Hermes rounds the number of results it asks for up (10, 20, 50, 100), so
  when deAPI refuses that number the search is sent once more without it and deAPI returns its
  default number of results. A refused call is not charged.

## Errors

Image, video and transcription errors come back with an `error_type`: `auth_error`, `insufficient_balance`,
`key_limit_exceeded`, `rate_limited`, `invalid_request` (with deAPI's field messages),
`job_failed` (with deAPI's failure reason, whether a retry may help and whether the charge was
refunded), `timeout` and `unknown_state`. Speech errors are raised with the same messages, and
Hermes reports them as a failed `text_to_speech` call.

A submit is never sent twice. Only a `429`, which deAPI returns before it accepts a job, is
retried. If the connection drops after a submit, or a job outlives the timeout, the error says
so and gives the `request_id`: the job may still run and be billed, so check the dashboard
before trying again.

## What this plugin does on your machine

- **Network**: prompts, source images, the text to speak, the recordings to transcribe, web
  search queries, the URLs to read and the API key go to `api.deapi.ai` only. Image URLs you pass as sources are downloaded by the plugin
  through Hermes's SSRF-guarded client, because deAPI takes source images as uploads. Result
  files are downloaded from deAPI's result URLs without the key.
- **Reads**: local image files you pass as sources (a file is read in full only when its header
  is a PNG, JPEG, GIF, BMP or WebP image header, so no other kind of file can be uploaded), and the
  audio file Hermes hands to the speech-to-text backend.
- **Writes**: generated images and videos under `$HERMES_HOME/cache/generated/` through Hermes's
  helpers, and speech to the output file Hermes chooses. The model catalog is cached in memory
  only (10 minutes, keyed by a hash of the key).
- **Credentials**: `DEAPI_API_KEY`, read with `agent.secret_scope.get_secret`; never logged or
  put in error messages.
- **Cost**: every generation, every spoken reply and every transcription is billed to your deAPI
  account. With `tts.provider: deapi` each spoken reply is a paid request; with
  `stt.provider: deapi`, each voice message is; with `web.backend: deapi`, each web search and
  each page read.
- No telemetry, shell commands, background processes, extra Python dependencies or
  self-updating code.

## Why the native API

deAPI also has an OpenAI-compatible API, but the native API v2 fits Hermes's backends better:
its model list carries each model's limits and defaults (so sizes, clip lengths, voices and text
limits can be fitted per model), it lists every model on the plan including partner-served ones,
it reports the price and failure reason of each job, and image-to-video takes the first frame
directly.

## Development

The tests need a Hermes Agent checkout (the providers subclass its ABCs) and use a fake HTTP
layer; nothing touches the network.

```bash
HERMES_AGENT_DIR=/path/to/hermes-agent python -m pytest
ruff check .
hermes plugins validate . --install-deps
hermes plugins validate deapi-provider --install-deps
```

CI (`.github/workflows/tests.yml`) runs the same steps against the current Hermes Agent
`main` and against `v0.22.0`, the oldest supported release, on every push and pull request, and
weekly. Security reports: see `SECURITY.md`.

## License

MIT
