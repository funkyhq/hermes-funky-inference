"""The submit-and-poll client, against a scripted stand-in for the funky API."""

import json

import httpx
import openai
import pytest


def job(status="queued", **fields) -> dict:
    return {"id": "resp_1", "object": "response", "status": status, "model": "gpt-6-luna", "output": [], "usage": None, **fields}


MESSAGE = {
    "type": "message",
    "role": "assistant",
    "id": "msg_1",
    "status": "completed",
    "phase": "final_answer",
    "content": [{"type": "output_text", "text": "Nothing.", "annotations": []}],
}
TOOL_CALL = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "todo", "arguments": "{}", "status": "completed"}
USAGE = {
    "input_tokens": 1000,
    "input_tokens_details": {"cached_tokens": 600, "cache_write_tokens": 0},
    "output_tokens": 200,
    "output_tokens_details": {"reasoning_tokens": 50},
    "total_tokens": 1200,
    "cost": {"charged_usd": 0.000073, "baseline_usd": 0.000146, "saved_usd": 0.000073},
}


class FakeFunky:
    """Answers each request with the next scripted reply, and repeats the last one after that.

    A reply is a `(status, body)` pair or an exception to raise. `requests` keeps what was sent.
    """

    def __init__(self, *replies) -> None:
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []
        self.slept: list[float] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        status, body = reply
        return httpx.Response(status, json=body)

    def client(self, client_module, **kwargs):
        # Each test starts with nothing remembered, unless it passes its own memory of calls.
        kwargs.setdefault("unfinished", client_module._Unfinished())
        return client_module.FunkyClient(
            api_key="funky-key",
            base_url="https://funky.example/v1/",
            http_client=httpx.Client(transport=httpx.MockTransport(self)),
            sleep=self.slept.append,
            **kwargs,
        )

    @property
    def keys(self) -> list[str]:
        return [r.headers["idempotency-key"] for r in self.requests if r.method == "POST"]


def test_a_call_is_submitted_then_polled_until_it_ends(client_module):
    funky = FakeFunky(
        (200, job("queued")),
        (200, job("queued")),
        (200, job("in_progress")),
        (200, job("completed", output=[MESSAGE], usage=USAGE, service_tier="flex")),
    )
    events = list(funky.client(client_module).responses.create(model="gpt-6-luna", input="hi", stream=True))

    assert [event["type"] for event in events] == [
        "response.created",
        "response.in_progress",
        "response.in_progress",
        "response.in_progress",
        "response.output_item.done",
        "response.completed",
    ]
    assert [(r.method, r.url.path) for r in funky.requests] == [
        ("POST", "/v1/responses"),
        ("GET", "/v1/responses/resp_1"),
        ("GET", "/v1/responses/resp_1"),
        ("GET", "/v1/responses/resp_1"),
    ]
    assert all(r.headers["authorization"] == "Bearer funky-key" for r in funky.requests)

    # The answer, in both of the styles Hermes reads events in.
    done, end = events[-2], events[-1]
    assert done["item"] == MESSAGE and done.item.phase == "final_answer"
    assert done.item.content[0].text == "Nothing."
    assert end.response.status == "completed" and end.response.service_tier == "flex"
    assert end.response.usage.input_tokens == 1000
    assert end["response"]["usage"]["cost"]["saved_usd"] == 0.000073
    assert getattr(end.response, "no_such_field", "default") == "default"


def test_only_the_fields_funky_accepts_are_sent(client_module):
    funky = FakeFunky((200, job("completed")))
    list(
        funky.client(client_module).responses.create(
            model="gpt-6-luna",
            input=[{"role": "user", "content": "hi"}],
            instructions="Be brief.",
            tools=[{"type": "function", "name": "todo"}],
            store=False,
            include=["reasoning.encrypted_content"],
            reasoning={"effort": "medium"},
            prompt_cache_key="run-1",
            max_output_tokens=None,
            # What funky refuses:
            stream=True,
            service_tier="priority",
            truncation="auto",
            extra_headers={"x": "y"},
        )
    )
    assert json.loads(funky.requests[0].content) == {
        "model": "gpt-6-luna",
        "input": [{"role": "user", "content": "hi"}],
        "instructions": "Be brief.",
        "tools": [{"type": "function", "name": "todo"}],
        "store": False,
        "include": ["reasoning.encrypted_content"],
        "reasoning": {"effort": "medium"},
        "prompt_cache_key": "run-1",
    }


def test_fields_hermes_passes_in_extra_body_are_part_of_the_request(client_module):
    funky = FakeFunky((200, job("completed")))
    list(
        funky.client(client_module).responses.create(
            model="gpt-6-luna",
            instructions="Be brief.",
            stream=True,
            extra_body={
                "input": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "name": "todo"}],
                "some_gateway_option": True,
            },
        )
    )
    assert json.loads(funky.requests[0].content) == {
        "model": "gpt-6-luna",
        "instructions": "Be brief.",
        "input": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "name": "todo"}],
    }


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_a_call_hermes_gave_up_on_and_repeats_reaches_the_same_job(client_module):
    """Hermes builds a new client for the repeated call, so the memory is shared between clients."""
    unfinished = client_module._Unfinished()
    funky = FakeFunky((200, job("queued")))

    first = funky.client(client_module, unfinished=unfinished).responses.create(model="gpt-6-luna", input="hi", stream=True)
    next(first), next(first)
    first.close()  # Hermes stops reading: its time limit for one call has passed

    second = funky.client(client_module, unfinished=unfinished).responses.create(model="gpt-6-luna", input="hi", stream=True)
    next(second)

    assert len(funky.keys) == 2 and funky.keys[0] == funky.keys[1]


def test_different_requests_are_different_jobs(client_module):
    unfinished = client_module._Unfinished()
    funky = FakeFunky((200, job("queued")))
    for text, base_url in (("hi", None), ("hello", None), ("hi", "https://other.example/v1")):
        client = funky.client(client_module, unfinished=unfinished)
        if base_url:
            client.base_url = base_url
        next(client.responses.create(model="gpt-6-luna", input=text))
    assert len(set(funky.keys)) == 3


def test_the_same_request_after_its_result_was_delivered_is_a_new_job(client_module):
    clock = Clock()
    unfinished = client_module._Unfinished(clock=clock)
    funky = FakeFunky((200, job("completed", output=[MESSAGE])))

    def call():
        return list(funky.client(client_module, unfinished=unfinished).responses.create(model="gpt-6-luna", input="hi"))

    call()
    # Hermes can give up just as the result arrives and repeat at once: still the same job.
    clock.now += client_module.REPEAT_GRACE_SECONDS - 1
    call()
    assert funky.keys[0] == funky.keys[1]

    # Later, the same request is new work, for example the next run of a scheduled task.
    clock.now += client_module.REPEAT_GRACE_SECONDS + 1
    call()
    assert funky.keys[2] != funky.keys[0]


def test_a_call_given_up_and_never_repeated_is_forgotten(client_module):
    clock = Clock()
    unfinished = client_module._Unfinished(clock=clock)
    funky = FakeFunky((200, job("queued")))

    def start():
        next(funky.client(client_module, unfinished=unfinished).responses.create(model="gpt-6-luna", input="hi"))

    start()
    clock.now += client_module.FORGET_AFTER_SECONDS + 1
    start()
    assert funky.keys[0] != funky.keys[1]


def test_polling_starts_quick_and_never_leaves_hermes_waiting_long(client_module):
    funky = FakeFunky((200, job("queued")))
    events = funky.client(client_module).responses.create(model="gpt-6-luna", input="hi")
    for _ in range(12):
        next(events)
    assert funky.slept[:5] == [0.5, 0.5, 1.0, 1.0, 2.0]
    # Hermes ends a call that is silent for 12 seconds.
    assert max(funky.slept) == 3.0


def test_a_tool_call_is_handed_over_as_an_item(client_module):
    funky = FakeFunky((200, job("completed", output=[TOOL_CALL], usage=USAGE)))
    events = list(funky.client(client_module).responses.create(model="gpt-6-luna", input="hi"))
    assert [event["type"] for event in events] == ["response.created", "response.output_item.done", "response.completed"]
    assert events[1].item.call_id == "call_1" and events[1].item.type == "function_call"


@pytest.mark.parametrize(
    ("status", "extra", "event_type"),
    [
        ("incomplete", {"incomplete_details": {"reason": "max_output_tokens"}, "output": [MESSAGE]}, "response.incomplete"),
        ("failed", {"error": {"code": "upstream_error", "message": "The upstream failed."}}, "response.failed"),
    ],
)
def test_a_job_that_does_not_complete_ends_the_stream_with_its_status(client_module, status, extra, event_type):
    funky = FakeFunky((200, job("queued")), (200, job(status, **extra)))
    events = list(funky.client(client_module).responses.create(model="gpt-6-luna", input="hi"))
    assert events[-1]["type"] == event_type
    assert events[-1].response.status == status
    if status == "failed":
        assert events[-1].response.error.message == "The upstream failed."
    else:
        assert events[-1].response.incomplete_details.reason == "max_output_tokens"


@pytest.mark.parametrize(
    ("status", "code", "error"),
    [
        (400, "unsupported_parameter", openai.BadRequestError),
        (401, "invalid_api_key", openai.AuthenticationError),
        (404, "model_not_found", openai.NotFoundError),
        (429, "rate_limit_exceeded", openai.RateLimitError),
        (503, "service_unavailable", openai.InternalServerError),
    ],
)
def test_a_refused_submit_raises_the_error_hermes_expects(client_module, status, code, error):
    body = {"error": {"type": "x", "code": code, "message": f"funky says {code}", "param": None}}
    funky = FakeFunky((status, body))
    with pytest.raises(error) as raised:
        funky.client(client_module).responses.create(model="gpt-6-luna", input="hi")
    assert raised.value.status_code == status
    assert f"funky says {code}" in str(raised.value)
    assert raised.value.body == body


def test_a_poll_that_fails_is_retried_and_the_call_goes_on(client_module):
    funky = FakeFunky(
        (200, job("queued")),
        httpx.ConnectError("network down"),
        (502, {"error": {"message": "bad gateway"}}),
        (200, job("completed", output=[MESSAGE])),
    )
    events = list(funky.client(client_module).responses.create(model="gpt-6-luna", input="hi"))
    assert events[-1]["type"] == "response.completed"
    assert len(funky.requests) == 4


def test_polls_that_keep_failing_end_the_call_with_a_connection_error(client_module):
    funky = FakeFunky((200, job("queued")), httpx.ConnectError("network down"))
    events = funky.client(client_module).responses.create(model="gpt-6-luna", input="hi")
    next(events)
    with pytest.raises(openai.APIConnectionError):
        next(events)
    assert len(funky.requests) == 1 + 1 + client_module.POLL_RETRIES


def test_the_base_url_is_visible_to_hermes_and_unknown_options_are_ignored(client_module):
    client = client_module.FunkyClient(api_key="k", base_url="https://funky.example/v1/", timeout=600, max_retries=2)
    assert client.base_url == "https://funky.example/v1"
    client.close()
