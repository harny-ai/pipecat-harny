# pipecat-harny

Harny gives every customer of your app their own AI agent, one that knows that customer and acts for them. This package brings the part that knows each customer to Pipecat voice agents: long-term memory that keeps up when facts change.

Harny built and maintains this package.

## Install

```bash
uv add pipecat-harny
```

Python 3.10+. Tested with Pipecat v1.17.0.

## Usage

Put `HarnyMemoryService` between the user context aggregator and the LLM:

```python
from pipecat_harny import HarnyMemoryService

memory = HarnyMemoryService(user="nadia")  # reads HARNY_API_KEY (no key yet? see below); "nadia" is YOUR id for the person

pipeline = Pipeline([
    transport.input(),
    stt,
    user_aggregator,
    memory,
    llm,
    tts,
    transport.output(),
    assistant_aggregator,
])
```

A person says "My dentist is on Thursday." On a later call they ask "When is my dentist?" The service adds one developer message to the model's context:

```
## What you remember about this person
These notes come from their past conversations and records, with the date each one happened. Use them when they help; where two notes disagree, the newer date wins.
- (2026-12-08) My dentist is on Thursday.
```

`user` is your own id for the person; add each person once first with `harny users add nadia`. The API reads only that person's memory, so one app key can serve every user safely.

A complete bot is in [`examples/harny_memory.py`](examples/harny_memory.py). Run it with `uv run examples/harny_memory.py` after setting `HARNY_API_KEY`, `DEEPGRAM_API_KEY`, `CARTESIA_API_KEY` and `OPENAI_API_KEY` in `.env`.

## Start without a key

You do not need an account first. From the project folder:

```bash
pip install harny
harny init --name "<business>" --about "<what the app does>" --customers "<who its customers are>"
```

That creates the app and saves `HARNY_API_KEY` to `.env` without printing it. Never print, log or commit the key. (Raw API route: `POST https://api.harny.ai/v1/auth/provision` with `{"app_name": "<business>"}`; the key is shown once.)

## Options

| Argument | Default | Meaning |
|---|---|---|
| `user` | required | Your id for the person |
| `api_key` | `HARNY_API_KEY` | App key (`fsa_`) |
| `base_url` | `https://api.harny.ai` | Harny API address |
| `level` | `medium` | How much evidence to recall (`low`, `medium`, `high`, `extra-high`) |
| `limit` | API default | Most facts recalled per turn (1 to 200) |
| `recall_timeout_secs` | `2.0` | How long a turn waits for recall before it goes on without memory |
| `save_user_messages` | `True` | Save what the person says after each turn |
| `position` | `1` | Where in the context the recalled facts are inserted |

## Behaviour an agent should know

- **Only the person's own messages are saved**, never the model's replies or system text.
- **A saved fact has a stable id** (hash of the person and the words), so saying the same words twice is one fact and costs nothing the second time.
- **A memory problem never fails the call.** If recall is refused or too slow, the turn goes on without memory and one warning with the error code is logged (never content, never keys).

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests use Pipecat's own `run_test` helper. They make no network call and no paid call.

Apache-2.0. https://harny.ai
