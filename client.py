"""A client for the funky API that Hermes can use where it expects a streaming Responses client.

Funky does not stream: a call is a job that is submitted and then polled. Hermes's Responses
transport wants `client.responses.create(stream=True, ...)` to return a stream of events. This
client submits the job, polls it, and hands Hermes the few events it needs:

    response.created            once the job is accepted
    response.in_progress        after every poll, so Hermes sees the call is alive
    response.output_item.done   one per output item, when the job ends
    response.completed          the end, with the token counts and the cost
      (or response.incomplete / response.failed)

This module has no Hermes imports, so it can be tested without Hermes.
"""

from __future__ import annotations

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


class _Responses:
    def __init__(self, client: FunkyClient) -> None:
        self._client = client

    def create(self, **request: Any) -> Iterator[dict[str, Any]]:
        """Submits the job and returns the events of its life. Blocks between events."""
        # Hermes passes the large fields (`input`, `tools`) in `extra_body`, as it does to the
        # OpenAI SDK, which merges them into the request body. So does this.
        fields = {**request, **(request.get("extra_body") or {})}
        body = {name: value for name, value in fields.items() if name in ACCEPTED_FIELDS and value is not None}
        # One key per call: if the submit has to be sent twice, funky returns the same job.
        job = self._client._send("POST", "/responses", json=body, headers={"Idempotency-Key": str(uuid.uuid4())})
        return self._events(job)

    def _events(self, job: dict[str, Any]) -> Iterator[dict[str, Any]]:
        for event in self._plain_events(job):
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
        **_ignored: Any,  # Hermes adds to what it passes over time
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self._headers = {**(default_headers or {}), "Authorization": f"Bearer {api_key}"}
        # Each HTTP call is short: funky answers a submit and a poll at once. The long wait is in
        # the polling loop, not in any one request.
        self._http = http_client or httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0))
        self._sleep = sleep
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
