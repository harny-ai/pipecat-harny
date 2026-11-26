"""Tests for HarnyMemoryService, run through Pipecat's own run_test helper."""

import pytest
from harny import HarnyAPIError
from pipecat.frames.frames import LLMContextFrame, TextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.tests.utils import run_test

from pipecat_harny import HarnyMemoryService
from tests.conftest import FakeClient


def turn(*messages):
    return LLMContext(messages=list(messages))


USER = {"role": "user", "content": "What is the Acme pilot budget?"}


def injected(context):
    return [m for m in context.get_messages() if "What you remember" in str(m.get("content"))]


def test_needs_a_user(fake):
    with pytest.raises(ValueError):
        HarnyMemoryService(user=" ", client=fake)


async def test_recalled_facts_reach_the_llm_context_and_the_turn_is_saved(fake):
    context = turn({"role": "system", "content": "Be brief."}, USER)
    service = HarnyMemoryService(user="nadia", client=fake)
    down, _ = await run_test(
        service, frames_to_send=[LLMContextFrame(context)], expected_down_frames=[LLMContextFrame]
    )
    (message,) = injected(context)
    assert message["role"] == "developer"
    assert "- (2026-03-01) Acme pilot budget: currently 40k." in message["content"]
    assert context.get_messages()[1] is message  # inserted at position 1, after the system message
    kinds = [c[0] for c in fake.calls]
    assert kinds == ["recall", "ingest"]
    assert fake.calls[0][2] == {"level": "medium", "limit": None, "user": "nadia"}
    assert fake.calls[1][1] == USER["content"] and fake.calls[1][2]["user"] == "nadia"
    assert len(fake.calls[1][2]["id"]) == 64
    assert down[0].context is context


async def test_the_models_replies_are_never_saved(fake):
    context = turn(
        USER,
        {"role": "assistant", "content": "It is 40k."},
        {"role": "user", "content": "And the date?"},
    )
    await run_test(
        HarnyMemoryService(user="nadia", client=fake), frames_to_send=[LLMContextFrame(context)]
    )
    assert [c[1] for c in fake.calls if c[0] == "ingest"] == ["And the date?"]


async def test_saving_can_be_switched_off(fake):
    await run_test(
        HarnyMemoryService(user="nadia", client=fake, save_user_messages=False),
        frames_to_send=[LLMContextFrame(turn(USER))],
    )
    assert [c[0] for c in fake.calls] == ["recall"]


async def test_a_new_turn_replaces_the_earlier_recall_and_the_same_words_recall_once(fake):
    context = turn(USER)
    service = HarnyMemoryService(user="nadia", client=fake)
    await run_test(
        service,
        frames_to_send=[LLMContextFrame(context), LLMContextFrame(context)],
        expected_down_frames=[LLMContextFrame, LLMContextFrame],
    )
    assert [c[0] for c in fake.calls].count("recall") == 1 and len(injected(context)) == 1
    context.add_message({"role": "user", "content": "And who owns it?"})
    await run_test(service, frames_to_send=[LLMContextFrame(context)])
    assert len(injected(context)) == 1 and [c[0] for c in fake.calls].count("recall") == 2


async def test_a_recall_problem_never_stops_the_call():
    err = HarnyAPIError("down", status_code=503, error_code="provider-down")
    context = turn(USER)
    service = HarnyMemoryService(user="nadia", client=FakeClient(fail=err))
    await run_test(
        service, frames_to_send=[LLMContextFrame(context)], expected_down_frames=[LLMContextFrame]
    )
    assert injected(context) == [] and context.get_messages() == [USER]


async def test_a_slow_recall_is_skipped_after_the_timeout():
    context = turn(USER)
    service = HarnyMemoryService(
        user="nadia", client=FakeClient(delay=0.5), recall_timeout_secs=0.05
    )
    await run_test(
        service, frames_to_send=[LLMContextFrame(context)], expected_down_frames=[LLMContextFrame]
    )
    assert injected(context) == []


async def test_other_frames_pass_through(fake):
    service = HarnyMemoryService(user="nadia", client=fake)
    await run_test(service, frames_to_send=[TextFrame("hello")], expected_down_frames=[TextFrame])
    assert fake.calls == []


async def test_the_real_sdk_sends_the_expected_requests(wire):
    service = HarnyMemoryService(user="nadia", client=wire, limit=5)
    await run_test(service, frames_to_send=[LLMContextFrame(turn(USER))])
    paths = sorted(
        r["path"].rsplit("/", 2)[-2] + "/" + r["path"].rsplit("/", 1)[-1] for r in wire.seen
    )
    assert paths == ["memory/ingest", "memory/recall"]
    recall = next(r for r in wire.seen if r["path"].endswith("/recall"))
    assert recall["user"] == "nadia"
    assert recall["body"] == {
        "query": USER["content"],
        "identity": "nadia",
        "level": "medium",
        "limit": 5,
    }
