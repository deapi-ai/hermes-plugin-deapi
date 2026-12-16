# deAPI chat models for Hermes Agent

Use [deAPI](https://deapi.ai)'s open-source chat models as a model provider in
[Hermes Agent](https://github.com/NousResearch/hermes-agent), with Hermes's own model picker and
API client. You need a deAPI API key from
[app.deapi.ai/settings/api-keys](https://app.deapi.ai/settings/api-keys). The plugin adds no
runtime dependencies.

This is the chat side. Image, video, speech and transcription backends are the separate `deapi`
plugin in the [same repository](../README.md); both read the same `DEAPI_API_KEY`.

## Connect

Install it from the Hermes plugin catalog by name:

```sh
hermes plugins install deapi-provider --enable
hermes model
```

If the installer asks for `DEAPI_API_KEY`, paste your key and press Enter. In `hermes model`,
select **deAPI**, keep the default endpoint, choose a model and pick a reasoning effort. Hermes
saves the key and the selection for the active profile; for a named profile use
`hermes -p PROFILE` for both commands.

Hermes 0.22.0 to 0.23.0 cannot read the current online catalog (it outgrew their size limit) and
only know the entries they shipped with. If the installer says `deapi-provider` is not in the
catalog, install the same plugin from GitHub:

```sh
hermes plugins install "https://github.com/deapi-ai/hermes-plugin-deapi#deapi-provider" --enable
```

## Configuration

Hermes reads `DEAPI_API_KEY` and sends requests to `https://oai.deapi.ai/v1`.
`DEAPI_OPENAI_BASE_URL` optionally selects another endpoint. The provider ID is `deapi`; use it in
`deapi:<model>` model syntax.

```sh
hermes chat --provider deapi -m deepseek-v4.1-flash
```

The picker offers the 21 chat models below. deAPI's model list also holds its image, speech and
transcription models; they stay out of the picker.

| Model | Context window | Image input |
|---|---:|---|
| `deepseek-v4.1-flash` (default) | 1,000,000 | Yes |
| `qwen3.8-flash` | 1,000,000 | Yes |
| `kimi-k3` | 1,000,000 | Yes |
| `qwen3.8-max` | 1,000,000 | Yes |
| `hy4-flash` | 1,000,000 | Yes |
| `hy4` | 1,000,000 | Yes |
| `deepseek-v4.1-flash-1017` | 1,000,000 | Yes |
| `qwen4-max` | 1,000,000 | Yes |
| `kimi-k3.1-pro` | 1,048,576 | Yes |
| `minimax-m4` | 1,048,576 | Yes |
| `minimax-m3.1-flash` | 1,048,576 | Yes |
| `mimo-v2.6-flash` | 1,050,000 | Yes |
| `glm-5.3` | 1,000,000 | No |
| `glm-5.3-flash` | 1,048,576 | Yes |
| `glm-5.4` | 1,048,576 | No |
| `gpt-6-luna` | 1,050,000 | Yes |
| `seed-2.1-turbo` | 262,144 | Yes |
| `seed-2.0-pro` | 262,144 | Yes |
| `seed-2.0-lite` | 262,144 | Yes |
| `seed-2.0-mini` | 262,144 | Yes |
| `deepseek-v4.1-flash:economy` | 1,048,576 | Yes |

`hy3` is no longer in the picker: deAPI retires it on 30 December 2026 (it then answers
`410 model_retired`). Use `hy4-flash` instead.

DeepSeek V4.1 Flash is the default and also runs Hermes's background tasks (compression,
summaries). `deepseek-v4.1-flash:economy` is the same model on a cheaper, slower route. Prices per
token are in `GET https://oai.deapi.ai/v1/models` (`pricing`) and on
[docs.deapi.ai](https://docs.deapi.ai/openai-compatibility). The plugin doesn't update itself: run
`hermes plugins update deapi-provider` from time to time for new models and fixes, then
`hermes model --refresh`.

## Reasoning

The plugin sends the top-level `reasoning_effort`: unset stays omitted (the model's default
applies) and off sends `none`. With reasoning on, a level a model does not take becomes the nearest
weaker one it does, or its weakest when none is weaker, and never `none`: Hermes's `ultra` becomes
`max`, and `minimal` becomes `low` on `gpt-6-luna`, which has no `minimal`. `glm-5.3` always thinks
and takes only `low`, `high` and `max`, so off sends `low` there. `glm-5.4`, `minimax-m4`,
`minimax-m3.1-flash` and `mimo-v2.6-flash` do not take `none`, so off sends `minimal` there;
`kimi-k3.1-pro` takes `none` but keeps thinking. On Hermes releases that support
it, the effort step of `hermes model` offers only the levels of the chosen model. Reasoning tokens
are billed as output.

## Cost

deAPI returns the amount it charged for each answer in `usage.cost`. The plugin hands that amount
to Hermes as the actual cost of the turn, so the cost shown per turn and in the live session total
is what deAPI billed, not an estimate from list prices (`hermes insights` still recomputes its
reports from list prices). When an answer has no `usage.cost`, Hermes falls back to
its own estimate.

## Scope

Prompts, tool definitions and results, attached images and model-list requests go to
`https://oai.deapi.ai/v1` (or `DEAPI_OPENAI_BASE_URL`) through Hermes's own client with
`DEAPI_API_KEY`, which Hermes reads. Every answer is billed to your deAPI account. The plugin
registers one model provider at import and nothing else: no tools, hooks, background work,
telemetry, credential files or update mechanism, and it opens no connections itself.

MIT license; the license text is included in the installed directory.
