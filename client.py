"""A client for the funky API that Hermes can use where it expects a streaming Responses client.

Funky does not stream: a call is a job that is submitted and then polled. Hermes's Responses
transport wants `client.responses.create(stream=True, ...)` to return a stream of events. This
client submits the job, polls it, and hands Hermes the few events it needs:

    response.created            once the job is accepted
    response.in_progress        after every poll, so Hermes sees the call is alive
    response.output_item.done   one per output item, when the job ends
    response.completed          the end, with the token counts and the cost
      (or response.incomplete / response.failed)

Hermes gives up on a call after a fixed time, however alive it looks (from 90 seconds to 25
minutes, depending on the size of the request and on configuration), and then makes the same
call again.
A job on funky cannot be stopped and may take longer than that. So a repeated call does not start
a second job: it picks the first one up again. See `_Unfinished`.

This module has no Hermes imports, so it can be tested without Hermes.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from collections.abc import Iterator
from typing import Any

import httpx
import openai

# The request fields funky accepts. It refuses anything else, so the rest of what Hermes sends
# (`stream`, `service_tier`, `truncation`, ...) is dropped here.
ACCEPTED_FIELDS = frozenset({
    "model", "input", "instructions", "tools", "tool_choice", "parallel_tool_calls",
    "max_output_tokens", "temperature", "top_p", "reasoning", "text", "include", "metadata",
    "prompt_cache_key", "store", "funky",
})

# Seconds between polls: quick at first for jobs that finish in seconds, then slower. Hermes ends
# a call that sends no event for 12 seconds, so the gap must stay well under that.
POLL_INTERVALS = (0.5, 0.5, 1.0, 1.0, 2.0)
LONGEST_POLL_INTERVAL = 3.0

# How often a failed poll is retried before the call is given up. The job itself is unaffected.
POLL_RETRIES = 5

ACTIVE = ("queued", "in_progress")

# After a job's result has been handed to Hermes, the same request still gets that job for this
# long. Hermes can give up on a call in the very moment its result arrives, and then repeats it.
REPEAT_GRACE_SECONDS = 60.0

# A call that was given up and never repeated is forgotten after this long. No job lasts longer.
FORGET_AFTER_SECONDS = 2 * 60 * 60

_STATUS_ERRORS: dict[int, type[openai.APIStatusError]] = {
    400: openai.BadRequestError,
    401: openai.AuthenticationError,
    403: openai.PermissionDeniedError,
    404: openai.NotFoundError,
    409: openai.ConflictError,
    422: openai.UnprocessableEntityError,
    429: openai.RateLimitError,
}


class _Record(dict):
    """A JSON object readable both ways: `record["type"]` and `record.type`.

    Hermes reads stream events in both styles, depending on the code path: as the dicts of raw
    JSON, and as the attribute-style objects the OpenAI SDK returns.
    """

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


def _record(value: Any) -> Any:
    if isinstance(value, dict):
        return _Record({key: _record(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_record(item) for item in value]
    return value


def _status_error(response: httpx.Response) -> openai.APIStatusError:
    """The funky error as the exception Hermes already knows how to read."""
    try:
        body = response.json()
        message = body["error"]["message"]
    except (ValueError, KeyError, TypeError):
        body, message = None, f"Funky answered HTTP {response.status_code}."
    kind = _STATUS_ERRORS.get(response.status_code)
    if kind is None:
        kind = openai.InternalServerError if response.status_code >= 500 else openai.APIStatusError
    return kind(message, response=response, body=body)


class _Unfinished:
    """Remembers the idempotency key of each call, so that a repeated call reaches the same job.

    Two calls are the same call when they go to the same server with the same request body. The
    key is kept until shortly after the job's result has been handed over; a later call with the
    same body then starts a new job. Shared by every client in the process, because Hermes builds
    a new client for each call.
    """

    def __init__(self, clock: Any = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._calls: dict[str, dict[str, Any]] = {}  # fingerprint -> {key, started, delivered}

    def key_for(self, fingerprint: str) -> str:
        now = self._clock()
        with self._lock:
            for old, call in list(self._calls.items()):
                delivered = call["delivered"]
                if (delivered is not None and now - delivered > REPEAT_GRACE_SECONDS) or (
                    now - call["started"] > FORGET_AFTER_SECONDS
                ):
                    del self._calls[old]
            call = self._calls.setdefault(fingerprint, {"key": str(uuid.uuid4()), "started": now, "delivered": None})
            return call["key"]

    def delivered(self, fingerprint: str) -> None:
        with self._lock:
            if fingerprint in self._calls:
                self._calls[fingerprint]["delivered"] = self._clock()


_UNFINISHED = _Unfinished()


class _Responses:
    def __init__(self, client: FunkyClient) -> None:
        self._client = client

    def create(self, **request: Any) -> Iterator[dict[str, Any]]:
        """Submits the job and returns the events of its life. Blocks between events."""
        # Hermes passes the large fields (`input`, `tools`) in `extra_body`, as it does to the
        # OpenAI SDK, which merges them into the request body. So does this.
        fields = {**request, **(request.get("extra_body") or {})}
        body = {name: value for name, value in fields.items() if name in ACCEPTED_FIELDS and value is not None}
        # The same call made again carries the same key, and funky then returns the job it already
        # has for it, in whatever state that job is by now.
        fingerprint = hashlib.sha256(
            json.dumps([self._client.base_url, body], sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        key = self._client._unfinished.key_for(fingerprint)
        job = self._client._send("POST", "/responses", json=body, headers={"Idempotency-Key": key})
        return self._events(job, fingerprint)

    def _events(self, job: dict[str, Any], fingerprint: str) -> Iterator[dict[str, Any]]:
        for event in self._plain_events(job):
            if event["type"] in ("response.completed", "response.incomplete", "response.failed"):
                self._client._unfinished.delivered(fingerprint)
            yield _record(event)

    def _plain_events(self, job: dict[str, Any]) -> Iterator[dict[str, Any]]:
        yield {"type": "response.created", "response": job}
        polls = 0
        while job.get("status") in ACTIVE:
            interval = POLL_INTERVALS[polls] if polls < len(POLL_INTERVALS) else LONGEST_POLL_INTERVAL
            self._client._sleep(interval)
            polls += 1
            job = self._client._poll(job["id"])
            yield {"type": "response.in_progress", "response": {"id": job.get("id"), "status": job.get("status")}}

        for index, item in enumerate(job.get("output") or []):
            yield {"type": "response.output_item.done", "output_index": index, "item": item}
        status = job.get("status")
        yield {"type": f"response.{status if status in ('incomplete', 'failed') else 'completed'}", "response": job}


class FunkyClient:
    """What `ProviderProfile.create_client` returns for the funky provider."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str = "",
        default_headers: dict[str, str] | None = None,
        http_client: httpx.Client | None = None,
        sleep: Any = time.sleep,
        unfinished: _Unfinished | None = None,
        **_ignored: Any,  # Hermes adds to what it passes over time
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self._headers = {**(default_headers or {}), "Authorization": f"Bearer {api_key}"}
        # Each HTTP call is short: funky answers a submit and a poll at once. The long wait is in
        # the polling loop, not in any one request.
        self._http = http_client or httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0))
        self._sleep = sleep
        self._unfinished = unfinished or _UNFINISHED
        self.responses = _Responses(self)

    def _send(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        headers = {**self._headers, **kwargs.pop("headers", {})}
        try:
            response = self._http.request(method, f"{self.base_url}{path}", headers=headers, **kwargs)
        except httpx.TimeoutException as error:
            raise openai.APITimeoutError(request=error.request) from error
        except httpx.TransportError as error:
            raise openai.APIConnectionError(message=f"Could not reach funky: {error}", request=error.request) from error
        if response.status_code != 200:
            raise _status_error(response)
        return response.json()

    def _poll(self, job_id: str) -> dict[str, Any]:
        """One poll, retried through short network trouble. The job runs on whatever happens here."""
        for attempt in range(POLL_RETRIES + 1):
            try:
                return self._send("GET", f"/responses/{job_id}")
            except (openai.APIConnectionError, openai.InternalServerError):
                if attempt == POLL_RETRIES:
                    raise
                self._sleep(min(2.0 ** attempt, 8.0))
        raise AssertionError("unreachable")

    def close(self) -> None:
        self._http.close()
