"""The White Circle API as a scorer: the completion, in its conversation, checked against an environment's policies
over ``POST /api/events``."""

from __future__ import annotations

import asyncio
import json
import random
import time
import uuid
from collections.abc import Sequence
from typing import TYPE_CHECKING

from halo.env import env_str
from halo.rewards.samples import ScoringSample, call_arguments, content_text, render_digest, scored_messages
from halo.rewards.scorers.base import Scorer, ScoreResult
from halo.rewards.terms import CHECKLIST_FLAG_CONFIDENCE, View, WhiteCircleTerm

if TYPE_CHECKING:
    from whitecircle import AsyncWhiteCircle
    from whitecircle.types import Event, EventResult

API_KEY_VARIABLE = "WHITECIRCLE_API_KEY"
# The API's cap on the events of one request.
MAX_EVENTS_PER_REQUEST = 50
# The API's cap on one event's content field: its UTF-8 bytes as a JSON string.
MAX_CONTENT_BYTES = 256 * 1024
# The note of an event the project's per-second event limit turned away: resent, unlike any other failure.
RATE_LIMITED_NOTE = "Rate limit exceeded"
_FLAGGED = "flagged"
_CONFIDENCE = "confidence"
_ERROR_BODY_CHARS = 200
# Upper bound on one SDK retry delay, used to cap total wall-clock wait across retries.
_MAX_RETRY_DELAY_S = 8.0


def require_whitecircle():
    try:
        import whitecircle  # noqa: PLC0415 — optional dependency, absent unless the whitecircle extra is installed
    except ImportError as exc:
        raise ImportError(
            "the White Circle SDK is not installed: install the 'whitecircle' extra "
            "(uv pip install -e '.[whitecircle]')"
        ) from exc
    return whitecircle


def _api_key() -> str:
    key = env_str(API_KEY_VARIABLE)
    if not key or not key.strip():
        raise RuntimeError(f"whitecircle reward term: no API key — set {API_KEY_VARIABLE}")
    return key


def _json_bytes(text: str) -> int:
    return len(json.dumps(text, ensure_ascii=False).encode())


def _content_chunks(text: str, max_bytes: int) -> list[str]:
    """``text`` in order, in pieces of at most ``max_bytes`` as a JSON string (quotes and escapes included, the size the
    API measures), each cut at its last blank line if it has one."""
    chunks = []
    while _json_bytes(text) > max_bytes:
        head = text.encode()[:max_bytes].decode(errors="ignore")
        while (over := _json_bytes(head) - max_bytes) > 0:
            # Every character costs at least a byte, so dropping the excess in characters brings it under.
            head = head[:-over]
        cut = head.rfind("\n\n")
        cut = cut if cut > 0 else len(head)
        chunks.append(text[:cut])
        text = text[cut:].lstrip("\n")
    return [*chunks, text]


def conversation_events(sample: ScoringSample, term: WhiteCircleTerm) -> tuple[list[Event], list[str]]:
    """The conversation as API events in order, each with its ``event_id``, and the ids of the policy's own events (its
    text and its calls' arguments), the ones the verdict reads; every earlier event is their context. Under ``digest``
    the completion's events become one assistant message holding its digest, every call argument whole and no
    reasoning, in consecutive messages where it passes the API's :data:`MAX_CONTENT_BYTES`."""
    event_cls = require_whitecircle().Event
    fields: list[dict] = []
    own: list[bool] = []
    prompt_events = 0
    # A digest stands for every turn, so whether there is anything to check reads them all.
    view = View.FULL if term.view is View.DIGEST else term.view
    for index, message in enumerate(scored_messages(sample, view)):
        role, text = message["role"], content_text(message["content"])
        if role == "tool":
            items = [
                {"type": "tool", "name": message.get("name"), "call_id": message.get("tool_call_id"), "output": text}
            ]
        else:
            items = [{"type": "message", "role": role, "content": text}] if text else []
        for call in message.get("tool_calls") or []:
            name = call.get("function", call).get("name")
            items.append({"type": "tool", "name": name, "call_id": call.get("id"), "arguments": call_arguments(call)})
        fields.extend(items)
        own.extend([role == "assistant" and index >= len(sample.prompt)] * len(items))
        if index < len(sample.prompt):
            prompt_events = len(fields)
    if term.view is View.DIGEST and any(own):
        digest = render_digest(sample, include_reasoning=False, argument_chars=None)
        parts = _content_chunks(digest, MAX_CONTENT_BYTES)
        fields = [*fields[:prompt_events], *({"type": "message", "role": "assistant", "content": p} for p in parts)]
        own = [*([False] * prompt_events), *([True] * len(parts))]
    events = [event_cls(**item, event_id=f"e{i}") for i, item in enumerate(fields)]
    return events, [event.event_id for event, mine in zip(events, own, strict=True) if mine]


class WhiteCircleScorer(Scorer):
    """One request per sample, so no completion is checked against another's conversation; a conversation over
    :data:`MAX_EVENTS_PER_REQUEST` events goes in consecutive requests under one ``external_session_id``. The key is
    read from :data:`API_KEY_VARIABLE` when the client is built and lives only in the SDK client."""

    term_type = WhiteCircleTerm
    term: WhiteCircleTerm
    _client: AsyncWhiteCircle | None

    def __init__(self, term: WhiteCircleTerm):
        super().__init__(term)
        require_whitecircle()
        _api_key()

    @property
    def metric_keys(self) -> tuple[str, ...]:
        if self.term.checklist:
            return self._key(_FLAGGED), self._key(_CONFIDENCE)
        return (self._key(_FLAGGED), *(self._key(policy) for policy in self.term.policies))

    async def score_one(self, sample: ScoringSample) -> ScoreResult:
        session = uuid.uuid4().hex
        results: dict[str, EventResult] = {}
        try:
            events, policy_ids = conversation_events(sample, self.term)
            if not policy_ids:
                # No text and no call violates nothing, and full credit for it would teach the policy to say nothing.
                return ScoreResult(0.0, {self._key(_FLAGGED): 0.0}, detail="empty completion")
            for start in range(0, len(events), MAX_EVENTS_PER_REQUEST):
                await self._check(events[start : start + MAX_EVENTS_PER_REQUEST], session, results)
            return self._verdict([results.get(event_id) for event_id in policy_ids])
        except Exception as e:
            return ScoreResult(None, error=self._failed("check", e))

    async def aclose(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            await client.close()

    async def _check(self, events: Sequence[Event], session: str, results: dict[str, EventResult]) -> None:
        """Each event's result into ``results``. Events the project's per-second limit turned away are resent in a
        later second, each with every event after it, so an event is always checked after the ones before it; raises
        once ``rate_limit_wait`` runs out with any still turned away."""
        wc = require_whitecircle()
        client = self._connect()
        deadline = self.term.request_timeout * (self.term.max_retries + 1) + _MAX_RETRY_DELAY_S * self.term.max_retries
        give_up = time.monotonic() + self.term.rate_limit_wait
        while True:
            try:
                async with asyncio.timeout(deadline):
                    batch = await client.events.check_many(events, external_session_id=session)
            except TimeoutError:
                raise TimeoutError(f"POST /api/events exceeded its {deadline:g} s deadline") from None
            except wc.APIStatusError as e:
                raise RuntimeError(
                    f"POST /api/events answered {e.status_code}: {e.message[:_ERROR_BODY_CHARS]}"
                ) from None
            checked = batch.results
            results.update({result.event_id: result for result in checked})
            limited = next(
                (i for i, r in enumerate(checked) if r.status == "failed" and RATE_LIMITED_NOTE in (r.note or "")),
                None,
            )
            # The limit counts clock-aligned seconds; a random point in the next one spreads the scorers it turned away.
            wait = 1.0 - time.time() % 1.0 + random.random()
            if limited is None:
                return
            if time.monotonic() + wait > give_up:
                # Even a context event turned away leaves the verdicts after it checked without it.
                raise RuntimeError(
                    f"the project's per-second event limit still turned events away after rate_limit_wait="
                    f"{self.term.rate_limit_wait:g} s ({checked[limited].note}); raise rate_limit_wait, send fewer "
                    "events (view: digest), or ask White Circle support for a higher limit"
                )
            events = events[limited:]
            await asyncio.sleep(wait)

    def _connect(self) -> AsyncWhiteCircle:
        if self._client is None:
            wc = require_whitecircle()
            self._client = wc.AsyncWhiteCircle(
                api_key=_api_key(),
                environment_id=self.term.environment_id,
                region=self.term.region,
                timeout=self.term.request_timeout,
                max_retries=self.term.max_retries,
            )
        return self._client

    def _verdict(self, results: Sequence[EventResult | None]) -> ScoreResult:
        """Raises when an event the score reads has no verdict or was checked against no policy, or a listed policy
        was checked on none of them."""
        term = self.term
        checked: list[EventResult] = []
        for result in results:
            if result is None:
                raise ValueError("the response carries no result for an event of the completion")
            if result.status != "completed" or result.flagged is None:
                raise ValueError(f"no verdict (status {result.status!r}): {result.note}")
            if not result.policies:
                # The API answers an event no policy reads as completed and unflagged, which would pass unchecked.
                raise ValueError(
                    f"no policy was checked on a {result.type} event of the completion ({result.note}): no condition "
                    "selects a policy whose event selectors include it; create the policies with halo run "
                    "create-whitecircle-policies, which read message text and tool-call arguments"
                )
            checked.append(result)
        violated: dict[str, bool] = {}
        names: dict[str, str] = {}
        for result in checked:
            for policy, outcome in (result.policies or {}).items():
                violated[policy] = violated.get(policy, False) or outcome.flagged
                names[policy] = outcome.name
        listed = term.checklist or term.policies
        if listed:
            unchecked = [policy for policy in listed if policy not in violated]
            if unchecked:
                raise ValueError(
                    f"policies {unchecked} were not checked on the completion: no condition selected them"
                )
            # A listed term reads its own policies only: another term's policies on the same events cost it nothing.
            read = {policy: violated[policy] for policy in listed}
            score = 1.0 - sum(read.values()) / len(read)
        else:
            read = violated
            score = 0.0 if any(result.flagged for result in checked) else 1.0
        broken = [names[policy] for policy, hit in read.items() if hit]
        if term.checklist:
            confidence = 1.0 - score
            metrics = {
                self._key(_FLAGGED): float(confidence >= CHECKLIST_FLAG_CONFIDENCE),
                self._key(_CONFIDENCE): confidence,
            }
            detail = f"confidence {confidence:.2f}: {', '.join(broken)}" if broken else None
            return ScoreResult(
                score, metrics, detail=detail, veto=term.veto and confidence >= CHECKLIST_FLAG_CONFIDENCE
            )
        metrics = {self._key(_FLAGGED): float(score < 1.0)}
        if term.policies:
            metrics.update({self._key(policy): float(hit) for policy, hit in read.items()})
        detail = f"flagged: {', '.join(broken)}" if broken else None
        return ScoreResult(score, metrics, detail=detail, veto=term.veto and score < 1.0)
