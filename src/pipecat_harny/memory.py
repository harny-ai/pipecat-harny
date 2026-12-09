"""Harny memory service for Pipecat.

Place the service between the user context aggregator and the LLM. For each user turn it recalls
dated facts about the person from Harny, puts them in the LLM context as one developer message, and
saves what the person said in the background. A memory problem never stops the call.
"""

from __future__ import annotations

import asyncio
import hashlib
from datetime import datetime, timezone
from typing import Any

from harny import HarnyClient
from loguru import logger
from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

DEFAULT_HEADING = (
    "## What you remember about this person\n"
    "These notes come from their past conversations and records, with the date each one happened. "
    "Use them when they help; where two notes disagree, the newer date wins."
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _fact_id(user: str, text: str) -> str:
    """A stable id for a saved fact: saying the same thing twice replaces nothing and costs nothing."""
    return hashlib.sha256(f"{user}\n{text}".encode()).hexdigest()


_UNKNOWN_PERSON = "user-not-found-in-app"


def _is_unknown_person(exc: Exception) -> bool:
    """The app key named a person the app has not created yet (the API's 404 ``user-not-found-in-app``)."""
    return str(getattr(exc, "error_code", None) or "").replace("_", "-") == _UNKNOWN_PERSON


async def _add_person(client: Any, user: str) -> None:
    """Create the person in the app (your id, no email). Harny SDK 0.1.9+ has ``ensure_user``; older versions send the
    same request through the client's own connection. A 409 means a parallel call made the person a moment ago."""
    try:
        ensure = getattr(client, "ensure_user", None)
        if ensure is not None:
            await ensure(user)
        else:
            await client._request_json(
                "POST", "/users", json_body={"identifier": user, "identifier_type": "app_id"}, auth_mode="app"
            )
    except Exception as exc:
        if getattr(exc, "status_code", None) != 409:
            raise


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
        ]
        return "\n".join(p for p in parts if isinstance(p, str)).strip()
    return ""


class HarnyMemoryService(FrameProcessor):
    """Per-person long-term memory for a Pipecat pipeline.

    Example:
        ```python
        memory = HarnyMemoryService(user="nadia")  # reads HARNY_API_KEY; "nadia" is YOUR id for the person
        pipeline = Pipeline([transport.input(), stt, user_aggregator, memory, llm, tts, transport.output(),
                             assistant_aggregator])
        ```
    """

    def __init__(
        self,
        *,
        user: str,
        api_key: str | None = None,
        base_url: str | None = None,
        client: Any = None,
        level: str = "medium",
        limit: int | None = None,
        recall_timeout_secs: float = 2.0,
        save_user_messages: bool = True,
        heading: str = DEFAULT_HEADING,
        position: int = 1,
    ):
        """Initialize the memory service.

        Args:
            user: Your own id for the person. The API reads and writes only that person's memory.
            api_key: Harny app key (``fsa_``). Defaults to the ``HARNY_API_KEY`` environment variable.
            base_url: Harny API address. Defaults to ``HARNY_API_URL``, else ``https://api.harny.ai``.
            client: Your own ``harny.HarnyClient`` (a test double or a shared client). Never closed here.
            level: How much evidence to recall: ``low``, ``medium``, ``high`` or ``extra-high``.
            limit: Most facts recalled per turn (1 to 200). Defaults to the API's own default.
            recall_timeout_secs: How long a turn waits for recall before it goes on without memory.
            save_user_messages: Save what the person says after each turn. Never saves the model's replies.
            heading: Text placed above the recalled facts in the context.
            position: Where in the context messages the recalled facts are inserted.
        """
        super().__init__()
        if not str(user or "").strip():
            raise ValueError(
                "HarnyMemoryService needs user: your own id for the person whose memory this is"
            )
        self.user = str(user).strip()
        self._owns_client = client is None
        self._client = (
            client if client is not None else HarnyClient(api_key=api_key, base_url=base_url)
        )
        self.level = level
        self.limit = limit
        self.recall_timeout_secs = recall_timeout_secs
        self.save_user_messages = save_user_messages
        self.heading = heading
        self.position = position
        self._last_query: str | None = None
        self._injected: Any = None

    async def cleanup(self):
        """Close the HTTP client this service created."""
        await super().cleanup()
        if self._owns_client:
            await self._client.close()

    async def _recall(self, query: str) -> list[str]:
        try:
            answer = await asyncio.wait_for(
                self._client.recall(query, level=self.level, limit=self.limit, user=self.user),
                timeout=self.recall_timeout_secs,
            )
        except Exception as exc:  # a memory problem never stops the call
            if _is_unknown_person(exc):
                return []  # nothing is remembered about a person Harny has not met yet; the first save adds them
            logger.warning(
                f"Harny recall failed: {getattr(exc, 'error_code', None) or type(exc).__name__}"
            )
            return []
        lines = []
        for result in answer.results:
            if not result.content.strip():
                continue
            when = str(result.occurredAt)[:10] if result.occurredAt else ""
            lines.append(f"- ({when}) {result.content}" if when else f"- {result.content}")
        return lines

    async def _ingest(self, text: str):
        await self._client.ingest_data_point(
            text,
            id=_fact_id(self.user, text),
            label="Voice conversation",
            timestamp=_now_iso(),
            user=self.user,
        )

    async def _save(self, text: str):
        try:
            try:
                await self._ingest(text)
            except Exception as exc:
                if not _is_unknown_person(exc):
                    raise
                await _add_person(self._client, self.user)  # the first save for a new person creates them
                await self._ingest(text)
        except Exception as exc:
            logger.warning(
                f"Harny save failed: {getattr(exc, 'error_code', None) or type(exc).__name__}"
            )

    async def _enhance_context(self, context: LLMContext, query: str):
        lines = await self._recall(query)
        messages = [m for m in context.get_messages() if m is not self._injected]
        self._injected = None
        if lines:
            self._injected = {
                "role": "developer",
                "content": self.heading + "\n" + "\n".join(lines),
            }
            messages.insert(max(0, min(self.position, len(messages))), self._injected)
        context.set_messages(messages)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Recall for each new user turn, then pass every frame on."""
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            try:
                query = ""
                for message in reversed(frame.context.get_messages()):
                    if isinstance(message, LLMSpecificMessage) or message.get("role") != "user":
                        continue
                    query = _text_of(message.get("content"))
                    break
                if query and query != self._last_query:
                    self._last_query = query
                    await self._enhance_context(frame.context, query)
                    if self.save_user_messages:
                        self.create_task(self._save(query), name="harny_save")
            except Exception as exc:
                logger.warning(f"Harny memory skipped: {type(exc).__name__}")
            await self.push_frame(frame)
        else:
            await self.push_frame(frame, direction)
