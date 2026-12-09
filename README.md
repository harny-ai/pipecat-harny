# pipecat-harny

Harny gives every customer of your app their own AI agent, one that knows that customer and acts for them. This package brings the part that knows each customer to Pipecat voice agents: long-term memory that keeps up when facts change.

## Install

```bash
uv add pipecat-harny
```

Python 3.10+. Pipecat 1.17 or newer.

## Usage

Put `HarnyMemoryService` between the user context aggregator and the LLM:

```python
from pipecat_harny import HarnyMemoryService

memory = HarnyMemoryService(user="nadia")  # reads HARNY_API_KEY; "nadia" is your own id for the person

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

When a caller asks "When is my dentist?", the model gets what they said before, newest first:

```
## What you remember about this person
These notes come from their past conversations and records, with the date each one happened. Use them when they help; where two notes disagree, the newer date wins.
- (2026-12-08) My dentist moved to Friday.
- (2026-11-20) My dentist is on Thursday.
```

`user` is your own id for the person. The API reads only that person's memory, so one app key can serve every user safely.

A complete bot is in [`examples/harny_memory.py`](examples/harny_memory.py). Run it with `uv run examples/harny_memory.py` after setting `HARNY_API_KEY`, `DEEPGRAM_API_KEY`, `CARTESIA_API_KEY` and `OPENAI_API_KEY` in `.env`.

## Start without a key

From the project folder:

```bash
pip install harny
harny init --name "<business>"
```

That creates the app and saves `HARNY_API_KEY` to `.env`.

## Options

| Argument | Default | Meaning |
|---|---|---|
| `user` | required | Your id for the person |
| `api_key` | `HARNY_API_KEY` | App key (`fsa_`) |
| `base_url` | `https://api.harny.ai` | Harny API address |
| `level` | `medium` | How much evidence to recall (`low`, `medium`, `high`, `extra-high`) |
| `limit` | API default | Most facts recalled per turn (1 to 200) |
| `recall_timeout_secs` | `2.0` | Seconds a turn waits for recall |
| `save_user_messages` | `True` | Save what the person says after each turn |
| `position` | `1` | Where in the context the recalled facts are inserted |

## How it behaves

- **Only the person's own messages are saved.**
- **A saved fact has a stable id**: the same words twice are one fact.

Apache-2.0. https://harny.ai
