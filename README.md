# hermes-funky-inference

A [Hermes Agent](https://github.com/NousResearch/hermes-agent) plugin that adds
**Funky Inference** as a model provider.

Funky serves work that can wait, at the cheaper "flex" prices of the upstream model providers.
It suits scheduled (cron) tasks. It is not for chat: an answer can take minutes when the
upstream is busy, and it arrives all at once.

## Requirements

- **Hermes Agent v0.23.3 or later.** The plugin supplies its own client through a hook that
  older versions do not have. On an older Hermes (tested: v0.17.0) the provider appears, but
  every call fails. Check with `hermes --version`; update with `hermes update`.
- A funky server to talk to, and its API key.

## Install

```sh
hermes plugins install funkyhq/hermes-funky-inference
```

Or by hand: copy `__init__.py`, `client.py` and `plugin.yaml` into
`~/.hermes/plugins/model-providers/funky/`.

Check that Hermes sees it:

```sh
hermes plugins list        # shows `funky`
```

## Configure

Set two environment variables, for example in `~/.hermes/.env`:

```sh
FUNKY_API_KEY=...                              # any value for a local funky server
FUNKY_BASE_URL=http://127.0.0.1:8000/v1        # the default; change it to use another server
```

Then send your scheduled tasks to funky and keep chat on your usual provider. In
`~/.hermes/config.yaml`:

```yaml
cron:
  model: gpt-6-luna
  model_provider: funky
```

Or pin one job: `hermes cron create "every 24h" "..." --model gpt-6-luna --provider funky`.

To try it without cron:

```sh
hermes -z "Reply with one word." --provider funky -m gpt-6-luna
```

The models funky serves are listed by `GET /v1/models` on the funky server; Hermes reads that
list by itself.

## How it works

Funky has no streaming. A call is a job: it is submitted, then polled until it ends. Hermes
expects a stream of events from a Responses provider, so the plugin's client
(`client.py`) submits the job, polls it, and hands Hermes the events it needs:

| Event | When |
|---|---|
| `response.created` | The job is accepted |
| `response.in_progress` | After every poll, at most 3 seconds apart, so Hermes sees the call is alive |
| `response.output_item.done` | Once per output item, when the job ends |
| `response.completed` | The end, with token counts and cost. Or `response.incomplete` / `response.failed` |

Each call carries its own `Idempotency-Key`, so a submit that has to be sent twice starts one
job, not two.

## Limits

- **No partial output.** Hermes shows nothing until the whole answer is there.
- **A job cannot be stopped.** If Hermes gives up on a call, the job still runs to its end on
  the funky server and is still charged.
- **Text and function tools only.** Funky refuses images and hosted tools.
- **Hermes does not show what funky charged or saved.** The plugin does not pass funky's cost to
  Hermes, so the cost in `/usage` and in Hermes's dashboard is Hermes's own estimate, if it shows
  one at all. What each job cost and saved is reported by funky.

## Development

```sh
uv run pytest
```

The tests need neither Hermes nor a funky server: a small stand-in replaces each.

To try a change in a real Hermes without touching your own setup, point `HERMES_HOME` at a
throwaway directory and copy the plugin into it:

```sh
export HERMES_HOME=$HOME/hermes-funky-test
mkdir -p $HERMES_HOME/plugins/model-providers/funky
cp __init__.py client.py plugin.yaml $HERMES_HOME/plugins/model-providers/funky/
FUNKY_API_KEY=local hermes -z "Reply with one word." --provider funky -m gpt-6-luna
```
