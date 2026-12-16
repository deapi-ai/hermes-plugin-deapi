# Changelog

## deapi-provider 1.1.0

- Nine new chat models in the picker: `hy4-flash`, `hy4`, `deepseek-v4.1-flash-1017`, `qwen4-max`,
  `kimi-k3.1-pro`, `minimax-m4`, `minimax-m3.1-flash`, `mimo-v2.6-flash` and `glm-5.4` (21 in all),
  each with its context window, image input and reasoning levels.
- `hy3` is dropped from the picker: deAPI retires it on 30 December 2026. Use `hy4-flash`.

The `deapi` plugin at the repository root is unchanged (0.5.0).

## 0.5.0

- `web_search` and `web_extract` backend (`web.backend: deapi`, or `web.search_backend` /
  `web.extract_backend`): web search on `POST /api/v2/web/search`, with each result's most
  relevant passages as its description, and page text on `POST /api/v2/web/contents`. Both are
  synchronous. Search results carry deAPI's `cost_usd` and `request_id`; a page deAPI could not
  read keeps its `status` and `reason` (such as `fetch_failed`) in the error, and is not charged.
  Used only when selected: the key alone does not make deAPI the web backend. Web search is in
  limited availability; accounts without access get a 404, reported as not available for the
  account. Only a 429 is retried, and a search whose result count deAPI refuses (a 422 on
  `limit`, not charged) is sent once more without it; a failed call (5xx) is reported with
  deAPI's own message and code. `web.deapi.mode` picks `quick` or `balanced`.
- Fast transcription for short voice messages (`stt.deapi.sync: true`, off by default): the
  speech-to-text backend first sends a recording to `POST /api/v2/audio/transcriptions/sync`
  (`FluidSpeechPro`, or `stt.deapi.sync_model`) and gets the text in the response, with no job to
  poll. When deAPI turns a recording down as too long or too large, or answers a 404 or a 422 on
  `model` (fast transcription not available for the request), the recording falls back to the
  regular transcription with the same upload and a `note`; after a 404 / 422 on `model` fast
  transcription is skipped for that key for an hour. Other errors are reported and never retried
  on the other endpoint, so a recording is not billed twice. The limits are deAPI's and are not
  checked or quoted by the plugin.
- The README, comments and tests no longer name Whisper Large V3, which deAPI has retired; the
  default transcription model stays Whisper Large V3 CT2.

## deapi-provider 1.0.0

New plugin in `deapi-provider/`, listed separately from `deapi`: deAPI as a Hermes model provider
(`hermes model` → deAPI, or `--provider deapi`).

- The 13 chat models on deAPI's OpenAI-compatible API (`https://oai.deapi.ai/v1`); image, speech
  and transcription models from the same model list stay out of the picker.
- Context window, tool support, reasoning and image input declared per model.
- `reasoning_effort` sent at the top level and clamped to each model's levels, never down to
  `none` while reasoning is on (`glm-5.3`: `low`/`high`/`max`; `gpt-6-luna`: no `minimal`), and the
  effort step of `hermes model` offers each model's levels where Hermes supports it.
- The cost of each answer is the amount deAPI charged (`usage.cost`), reported to Hermes as the
  actual cost.
- Same `DEAPI_API_KEY` as the `deapi` plugin; `DEAPI_OPENAI_BASE_URL` overrides the endpoint.
  Requires Hermes Agent 0.22.0 or newer.

The `deapi` plugin at the repository root is unchanged (0.4.0).

## 0.4.0

- `text_to_speech` backend (`tts.provider: deapi`): speech with the preset voices of the key's
  speech models (Kokoro by default, Chatterbox, Qwen3-TTS CustomVoice), voices by id or name,
  language from the voice or `tts.deapi.language`, speed clamped to the model, the model's text
  limits checked before submitting. Output is MP3; Hermes converts it for voice bubbles.
- Speech-to-text backend (`stt.provider: deapi`): voice messages and voice-mode recordings on
  `POST /api/v2/audio/transcriptions`, Whisper Large V3 CT2 by default, with Hermes's language
  hint.
- Speech results are downloaded through Hermes's SSRF-guarded client.
- The development-only `pyproject.toml` is replaced by `ruff.toml` and `pytest.ini`: Hermes
  0.22.x refused to enable a plugin whose `pyproject.toml` has no `[project]` table, so 0.3.x
  could be installed there but not enabled. Requires Hermes Agent 0.22.0 or newer, as before.

## 0.3.1

- Fixed the links in setup prompts and error messages: API keys at
  https://app.deapi.ai/settings/api-keys, top-ups at https://app.deapi.ai/billing, job history at
  https://app.deapi.ai/dashboard (0.3.0 pointed to a page that does not exist).

## 0.3.0

Rewritten for the current Hermes plugin API and the plugin catalog. Replaces the two 0.2
plugins (`deapi-image`, `deapi-video`) with one plugin, `deapi`, at the repository root.
To upgrade, remove the old ones (`hermes plugins remove deapi-image`, `hermes plugins remove
deapi-video`) and install this one. `DEAPI_API_KEY` stays the same.


- `image_generate` backend: text-to-image and image editing on deAPI's native API v2.
- `video_generate` backend: text-to-video and image-to-video.
- Models, limits and defaults from the key's live `GET /api/v2/models`.
