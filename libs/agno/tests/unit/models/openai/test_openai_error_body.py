"""Error messages from OpenAI-compatible servers that do not nest them under ``error``.

https://github.com/agno-agi/agno/issues/12498
"""

import json

import httpx
import pytest
from openai import AsyncOpenAI, OpenAI

from agno.exceptions import ContextWindowExceededError, ModelProviderError
from agno.models.fallback import FallbackConfig, get_fallback_models
from agno.models.message import Message
from agno.models.openai import OpenAIChat, OpenAIResponses
from agno.utils.openai import openai_error_body

OVERFLOW = "This model's maximum context length is 8192 tokens. However, you requested 9000 tokens."

NESTED = {"error": {"object": "error", "message": OVERFLOW, "type": "BadRequestError", "param": None, "code": 400}}
FLAT = {"object": "error", "message": OVERFLOW, "type": "BadRequestError", "param": None, "code": 400}


@pytest.mark.parametrize(
    "response, expected",
    [
        (httpx.Response(400, json=NESTED), NESTED["error"]),
        (httpx.Response(400, json=FLAT), FLAT),
        (httpx.Response(400, json={"error": "plain text error"}), "plain text error"),
        (httpx.Response(400, json={"detail": "no message here"}), {}),
        (httpx.Response(400, text="[1, 2]"), "[1, 2]"),
        (httpx.Response(502, text="Bad Gateway"), "Bad Gateway"),
    ],
    ids=["nested", "flat", "error-string", "no-message", "json-list", "not-json"],
)
def test_openai_error_body(response, expected):
    assert openai_error_body(response) == expected


async def _invoke(model, mode):
    messages = [Message(role="user", content="hi")]
    assistant = Message(role="assistant")
    if mode == "sync":
        model.invoke(messages, assistant)
    elif mode == "async":
        await model.ainvoke(messages, assistant)
    elif mode == "sync_stream":
        list(model.invoke_stream(messages, assistant))
    else:
        [chunk async for chunk in model.ainvoke_stream(messages, assistant)]


@pytest.mark.parametrize("model_class", [OpenAIChat, OpenAIResponses])
@pytest.mark.parametrize("mode", ["sync", "async", "sync_stream", "async_stream"])
@pytest.mark.parametrize("payload", [NESTED, FLAT], ids=["nested", "flat"])
async def test_provider_message_reaches_the_error(model_class, mode, payload):
    transport = httpx.MockTransport(lambda request: httpx.Response(400, content=json.dumps(payload)))
    with OpenAI(api_key="test", http_client=httpx.Client(transport=transport), max_retries=0) as client:
        async with AsyncOpenAI(
            api_key="test", http_client=httpx.AsyncClient(transport=transport), max_retries=0
        ) as async_client:
            model = model_class(id="small", client=client, async_client=async_client)
            with pytest.raises(ModelProviderError) as exc_info:
                await _invoke(model, mode)

    error = exc_info.value
    assert error.message == OVERFLOW
    # The message is what lets a context overflow reach its fallback models.
    fallback = OpenAIChat(id="big")
    assert get_fallback_models(FallbackConfig(on_context_overflow=[fallback]), error) == [fallback]
    assert isinstance(ModelProviderError.classify(error), ContextWindowExceededError)
