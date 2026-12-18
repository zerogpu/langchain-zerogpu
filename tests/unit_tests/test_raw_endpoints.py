"""Request shapes for the endpoints the SDK does not model (no network).

``/v1/systemone``, ``/v1/audio/speech`` and file content parts on
``/v1/chat/completions`` go through the SDK's underlying HTTP client. An
``httpx.MockTransport`` stands in for the network so the exact request body,
path, and timeout can be checked.
"""

import json
import typing as t

import httpx
import pytest
from zerogpu import AsyncZerogpuApi, ZerogpuApi

from langchain_zerogpu import (
    ZeroGPUClient,
    ZeroGPUDecideD1Tool,
    ZeroGPUError,
    ZeroGPUParseDocumentTool,
    ZeroGPUSynthesizeSpeechChatterboxTool,
)

VALID_KEY = "zgpu-api-secret-value"

Handler = t.Callable[[httpx.Request], httpx.Response]


def _client(handler: Handler) -> ZeroGPUClient:
    client = ZeroGPUClient(api_key=VALID_KEY, project_id="p")
    transport = httpx.MockTransport(handler)
    client._sync = ZerogpuApi(
        api_key=VALID_KEY,
        project_id="p",
        httpx_client=httpx.Client(transport=transport),
    )
    client._async = AsyncZerogpuApi(
        api_key=VALID_KEY,
        project_id="p",
        httpx_client=httpx.AsyncClient(transport=transport),
    )
    return client


def test_decide_d1_posts_to_systemone() -> None:
    seen: dict[str, t.Any] = {}
    answer = {
        "model": "d1.2",
        "answers": {"refund": {"type": "noul", "noul": 0.97}},
        "usage": {"input_tokens": 42, "output_tokens": 0, "total_tokens": 42},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=answer)

    tool = ZeroGPUDecideD1Tool(client=_client(handler))
    questions = {"refund": {"type": "noul", "instructions": "Is this a refund?"}}
    result = tool.invoke({"state": "I want my money back", "questions": questions})

    assert seen["path"] == "/v1/systemone"
    assert seen["body"] == {
        "model": "d1.2",
        "state": "I want my money back",
        "questions": questions,
    }
    assert result == answer


# The event loop needs a local socket pair for its self-pipe; the request itself
# still never leaves the mock transport.
@pytest.mark.enable_socket
async def test_decide_d1_async_posts_to_systemone() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/systemone"
        return httpx.Response(200, json={"answers": {}, "model": "d1.2"})

    tool = ZeroGPUDecideD1Tool(client=_client(handler))
    result = await tool.ainvoke(
        {"state": {"a": 1}, "questions": {"q": {"type": "noul"}}}
    )
    assert result["model"] == "d1.2"


def test_systemone_validation_error_surfaces_detail() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        detail = [{"loc": ["body", "questions"], "msg": "too many", "type": "x"}]
        return httpx.Response(422, json={"detail": detail})

    client = _client(handler)
    with pytest.raises(ZeroGPUError, match=r"422.*too many"):
        client.systemone(model="d1.2", state="s", questions={"q": {"type": "noul"}})


def test_parse_document_sends_a_file_part_with_a_long_timeout() -> None:
    seen: dict[str, t.Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        seen["timeout"] = request.extensions.get("timeout")
        message = {"role": "assistant", "content": "# Invoice"}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    tool = ZeroGPUParseDocumentTool(client=_client(handler))
    url = "https://example.com/invoice.pdf"
    result = tool.invoke({"file": url, "filename": "invoice.pdf"})

    assert result == "# Invoice"
    assert seen["path"] == "/v1/chat/completions"
    assert seen["body"] == {
        "model": "unlimited-ocr",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "file",
                        "file": {"file_data": url, "filename": "invoice.pdf"},
                    }
                ],
            }
        ],
    }
    assert seen["timeout"]["read"] == 100


def test_speech_returns_summary_and_audio_artifact() -> None:
    seen: dict[str, t.Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=b"ID3fake-mp3")

    tool = ZeroGPUSynthesizeSpeechChatterboxTool(client=_client(handler))
    message = tool.invoke(
        {
            "type": "tool_call",
            "id": "call-1",
            "name": tool.name,
            "args": {"text": "[happy] Hello there."},
        }
    )

    assert seen["path"] == "/v1/audio/speech"
    assert seen["body"] == {
        "model": "chatterbox",
        "input": "[happy] Hello there.",
        "response_format": "mp3",
    }
    assert message.artifact == b"ID3fake-mp3"
    assert "11 bytes" in message.content


def test_nano_speech_uses_chatterbox_nano() -> None:
    from langchain_zerogpu import ZeroGPUSynthesizeSpeechTool

    seen: dict[str, t.Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=b"mp3")

    tool = ZeroGPUSynthesizeSpeechTool(client=_client(handler))
    content, audio = tool._run(text="Hi.")
    assert seen["body"]["model"] == "chatterbox-nano"
    assert audio == b"mp3"
    assert "chatterbox-nano" in content
