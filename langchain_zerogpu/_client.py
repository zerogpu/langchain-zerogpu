"""Thin wrapper around the official ZeroGPU Python SDK (``zerogpu-api``).

This module centralises three concerns that every tool in the package shares:

* **Credential resolution** -- read the API key / project id from an explicit
  constructor argument first, then fall back to environment variables, and raise
  a clear error if neither is present.
* **SDK access** -- lazily construct (and reuse) the synchronous
  :class:`zerogpu.ZerogpuApi` and asynchronous :class:`zerogpu.AsyncZerogpuApi`
  clients so that a single :class:`ZeroGPUClient` can serve both ``_run`` and
  ``_arun`` code paths.
* **Error mapping** -- translate the SDK's HTTP errors (401/403/429/5xx) and
  network failures into short, actionable messages instead of leaking raw
  stack traces to the calling agent.

The API key is always stored as a :class:`pydantic.SecretStr` so it is never
rendered in logs or ``repr`` output.
"""

from __future__ import annotations

import json
import os
import typing as t

from pydantic import SecretStr
from zerogpu import AsyncZerogpuApi, ChatMessage, ZerogpuApi
from zerogpu.core.api_error import ApiError
from zerogpu.core.parse_error import ParsingError

API_KEY_ENV = "ZEROGPU_API_KEY"
"""Environment variable read when no ``api_key`` is passed explicitly."""

PROJECT_ID_ENV = "ZEROGPU_PROJECT_ID"
"""Environment variable read when no ``project_id`` is passed explicitly."""

API_KEY_PREFIX = "zgpu-api-"
"""Every valid ZeroGPU API key starts with this prefix."""


class ZeroGPUAuthError(ValueError):
    """Raised when credentials are missing, malformed, or rejected (401/403)."""


class ZeroGPUError(RuntimeError):
    """Raised for non-auth ZeroGPU failures (rate limits, 5xx, network)."""


def resolve_api_key(api_key: str | SecretStr | None) -> SecretStr:
    """Resolve and validate the ZeroGPU API key.

    Args:
        api_key: An explicit key (``str`` or :class:`~pydantic.SecretStr`), or
            ``None`` to fall back to the ``ZEROGPU_API_KEY`` environment
            variable.

    Returns:
        The key wrapped in a :class:`~pydantic.SecretStr`.

    Raises:
        ZeroGPUAuthError: If no key can be found, or the key does not start
            with the ``zgpu-api-`` prefix.
    """
    if api_key is None:
        raw = os.environ.get(API_KEY_ENV)
    elif isinstance(api_key, SecretStr):
        raw = api_key.get_secret_value()
    else:
        raw = api_key

    if not raw:
        raise ZeroGPUAuthError(
            "No ZeroGPU API key provided. Pass api_key=... or set the "
            f"{API_KEY_ENV} environment variable."
        )
    if not raw.startswith(API_KEY_PREFIX):
        raise ZeroGPUAuthError(
            f"Invalid ZeroGPU API key: it must start with {API_KEY_PREFIX!r}."
        )
    return SecretStr(raw)


def resolve_project_id(project_id: str | None) -> str:
    """Resolve the ZeroGPU project id, which is optional.

    The API treats ``x-project-id`` as an optional header that scopes a request
    to a specific project, so a missing project id is not an error. The pinned
    SDK types ``project_id`` as a required ``str`` and always sends the header,
    so "unset" is represented as the empty string -- which the API accepts.

    Args:
        project_id: An explicit project id, or ``None`` to fall back to the
            ``ZEROGPU_PROJECT_ID`` environment variable.

    Returns:
        The resolved project id, or ``""`` when none is configured.
    """
    return project_id or os.environ.get(PROJECT_ID_ENV) or ""


def _error_detail(body: t.Any) -> str:
    """Best-effort extraction of a human message from an SDK error body."""
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            return str(err["message"])
        if isinstance(body.get("message"), str):
            return str(body["message"])
        detail = body.get("detail")
        if isinstance(detail, list):
            # System One validation errors: {"detail": [{"loc", "msg", "type"}]}
            msgs = [
                str(item.get("msg"))
                for item in detail
                if isinstance(item, dict) and item.get("msg")
            ]
            if msgs:
                return "; ".join(msgs)
        if isinstance(detail, str) and detail:
            return detail
    if isinstance(body, str) and body:
        return body
    return ""


def _read(obj: t.Any, key: str) -> t.Any:
    """Read ``key`` from either a mapping or an object attribute."""
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def maybe_json(text: str) -> t.Any:
    """Parse ``text`` as JSON, returning the original string on failure.

    ZeroGPU classification / extraction models return their structured payload
    as a JSON-encoded string. Parsing it yields a native ``dict``/``list`` that
    is far more useful to an agent, while plain-text outputs pass through
    unchanged.

    Args:
        text: The raw output text from a ZeroGPU response.

    Returns:
        The parsed object, or the original string if it is not valid JSON.
    """
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return text


class ZeroGPUClient:
    """Reusable, credential-bound wrapper over the ZeroGPU SDK.

    A single instance can be shared across many tools. The underlying
    synchronous and asynchronous SDK clients are created lazily on first use.

    Args:
        api_key: ZeroGPU API key, or ``None`` to read ``ZEROGPU_API_KEY``.
        project_id: Optional ZeroGPU project id, or ``None`` to read
            ``ZEROGPU_PROJECT_ID``. Requests are unscoped when neither is set.
        base_url: Optional override for the API base URL (defaults to the SDK's
            production environment).
        timeout: Optional per-request timeout in seconds.
    """

    def __init__(
        self,
        api_key: str | SecretStr | None = None,
        project_id: str | None = None,
        *,
        base_url: str | None = None,
        timeout: float | None = None,
    ) -> None:
        self._api_key: SecretStr = resolve_api_key(api_key)
        self._project_id: str = resolve_project_id(project_id)
        self._base_url = base_url
        self._timeout = timeout
        self._sync: ZerogpuApi | None = None
        self._async: AsyncZerogpuApi | None = None

    # -- SDK client accessors ------------------------------------------------

    @property
    def sync_client(self) -> ZerogpuApi:
        """The lazily-constructed synchronous :class:`zerogpu.ZerogpuApi`."""
        if self._sync is None:
            self._sync = ZerogpuApi(
                api_key=self._api_key.get_secret_value(),
                project_id=self._project_id,
                base_url=self._base_url,
                timeout=self._timeout,
            )
        return self._sync

    @property
    def async_client(self) -> AsyncZerogpuApi:
        """The lazily-constructed async :class:`zerogpu.AsyncZerogpuApi`."""
        if self._async is None:
            self._async = AsyncZerogpuApi(
                api_key=self._api_key.get_secret_value(),
                project_id=self._project_id,
                base_url=self._base_url,
                timeout=self._timeout,
            )
        return self._async

    # -- error handling ------------------------------------------------------

    @staticmethod
    def _map_error(err: Exception) -> Exception:
        """Translate an SDK/transport exception into a clear package error."""
        if isinstance(err, ApiError):
            status = err.status_code
            detail = _error_detail(err.body)
            suffix = f" {detail}" if detail else ""
            if status == 401:
                return ZeroGPUAuthError(
                    "ZeroGPU authentication failed (401): the API key was "
                    f"rejected. Check {API_KEY_ENV}.{suffix}"
                )
            if status == 403:
                return ZeroGPUAuthError(
                    "ZeroGPU access denied (403): this project or API key does "
                    "not have access to the requested model. Check "
                    f"{PROJECT_ID_ENV} and your model entitlements.{suffix}"
                )
            if status == 402:
                return ZeroGPUError(
                    "ZeroGPU payment required (402): your quota is exhausted or "
                    "the project has no balance. Check your plan and billing "
                    f"details.{suffix}"
                )
            if status == 429:
                return ZeroGPUError(
                    "ZeroGPU rate limit exceeded (429): slow down or check your "
                    f"plan quota.{suffix}"
                )
            if status is not None and status >= 500:
                return ZeroGPUError(
                    f"ZeroGPU server error ({status}): the backend failed to "
                    f"process the request.{suffix}"
                )
            return ZeroGPUError(f"ZeroGPU request failed ({status}).{suffix}")
        return ZeroGPUError(f"ZeroGPU request could not be completed: {err}")

    # -- response parsing ----------------------------------------------------

    @classmethod
    def _select_text(cls, items: t.Any) -> str:
        """Pick the answer text out of a Responses API ``output`` list.

        Reasoning models (``gpt-oss-120b``) prepend a ``reasoning`` item whose
        block also carries a ``text`` field, so returning the first text block
        found would hand back the model's scratchpad instead of its answer. The
        first ``output_text`` block wins; anything that does not tag its block
        types falls back to the first text outside a reasoning item.

        Items may be SDK models (attribute access) or plain dicts, so that the
        same selection serves both a parsed response and a raw recovered body.
        """
        fallback = ""
        for item in items or []:
            item_type = _read(item, "type")
            for block in _read(item, "content") or []:
                text = _read(block, "text")
                if not isinstance(text, str) or not text:
                    continue
                if _read(block, "type") == "output_text":
                    return text
                if not fallback and item_type != "reasoning":
                    fallback = text
        if fallback:
            return fallback
        raise ZeroGPUError("ZeroGPU returned an empty response.")

    @classmethod
    def _response_text(cls, response: t.Any) -> str:
        """Extract the answer text from a Responses API result."""
        return cls._select_text(getattr(response, "output", None))

    @classmethod
    def _text_from_body(cls, body: t.Any) -> str:
        """Extract the answer text from a raw response body dict.

        Used to recover output when the SDK raises :class:`ParsingError`
        because the server response shape drifted from the SDK's model (for
        example, a renamed top-level field). The output blocks themselves are
        still present and valid, so the text can be read directly.
        """
        return cls._select_text(body.get("output") if isinstance(body, dict) else None)

    @classmethod
    def _recover_text(cls, err: ParsingError) -> str:
        """Recover output text from a :class:`ParsingError` raised on success.

        The SDK raises ``ParsingError`` only after a 2xx response fails schema
        validation; the body is a completed response whose output is intact, so
        the text is read from ``err.body`` rather than failing the call.
        """
        return cls._text_from_body(err.body)

    @staticmethod
    def _choice_text(choices: t.Any) -> str:
        """Extract the assistant message text from chat completion choices.

        The SDK models ``choices`` as a list of plain dicts, so the same
        extraction works for a parsed :class:`ChatCompletionResponse` and for a
        raw body recovered from a :class:`ParsingError`.
        """
        for choice in choices or []:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message")
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str) and content:
                    return content
        raise ZeroGPUError("ZeroGPU returned an empty response.")

    @classmethod
    def _recover_choice_text(cls, err: ParsingError) -> str:
        """Recover chat completion text from a ``ParsingError`` raised on 2xx."""
        body = err.body if isinstance(err.body, dict) else {}
        return cls._choice_text(body.get("choices"))

    # -- request helpers -----------------------------------------------------

    @staticmethod
    def _request_options(
        additional_body: dict[str, t.Any] | None,
    ) -> dict[str, t.Any] | None:
        if additional_body:
            return {"additional_body_parameters": additional_body}
        return None

    @classmethod
    def _build_kwargs(
        cls,
        *,
        model: str,
        text: str,
        system: str | None,
        metadata: dict[str, t.Any] | None,
        additional_body: dict[str, t.Any] | None,
    ) -> dict[str, t.Any]:
        """Assemble the ``create_response`` kwargs shared by sync and async.

        The passage is always sent as a plain-string ``input``. A ``system``
        prompt is carried as the Responses API ``instructions`` field (injected
        as a top-level body parameter), since the endpoint accepts only a
        string ``input`` and rejects a system/user message list.
        """
        body = dict(additional_body) if additional_body else {}
        if system:
            body["instructions"] = system
        kwargs: dict[str, t.Any] = {"model": model, "input": text}
        if metadata:
            kwargs["metadata"] = metadata
        options = cls._request_options(body or None)
        if options:
            kwargs["request_options"] = options
        return kwargs

    def responses(
        self,
        *,
        model: str,
        text: str,
        system: str | None = None,
        metadata: dict[str, t.Any] | None = None,
        additional_body: dict[str, t.Any] | None = None,
    ) -> str:
        """Call ``POST /v1/responses`` synchronously and return output text.

        Every tool in the package routes through this endpoint. The passage is
        sent as the request ``input``; when ``system`` is supplied (chat-style
        tools) the input becomes a system/user message pair instead of a string.

        Args:
            model: ZeroGPU model identifier.
            text: The input passage / user message.
            system: Optional system prompt, carried as the ``instructions``
                field.
            metadata: Optional model-specific metadata (e.g. GLiNER ``usecase``,
                ``schema``, ``labels``, ``threshold``, ``mask``).
            additional_body: Optional top-level body fields injected via the
                SDK's ``additional_body_parameters`` (e.g. ``categories`` for
                zero-shot classification).

        Returns:
            The first output text block.
        """
        kwargs = self._build_kwargs(
            model=model,
            text=text,
            system=system,
            metadata=metadata,
            additional_body=additional_body,
        )
        try:
            response = self.sync_client.responses.create_response(**kwargs)
        except ParsingError as err:
            return self._recover_text(err)
        except Exception as err:  # noqa: BLE001 - re-raised as mapped error
            raise self._map_error(err) from err
        return self._response_text(response)

    async def aresponses(
        self,
        *,
        model: str,
        text: str,
        system: str | None = None,
        metadata: dict[str, t.Any] | None = None,
        additional_body: dict[str, t.Any] | None = None,
    ) -> str:
        """Async counterpart of :meth:`responses`."""
        kwargs = self._build_kwargs(
            model=model,
            text=text,
            system=system,
            metadata=metadata,
            additional_body=additional_body,
        )
        try:
            response = await self.async_client.responses.create_response(**kwargs)
        except ParsingError as err:
            return self._recover_text(err)
        except Exception as err:  # noqa: BLE001 - re-raised as mapped error
            raise self._map_error(err) from err
        return self._response_text(response)

    @staticmethod
    def _chat_messages(text: str, system: str | None) -> list[ChatMessage]:
        """Build the message list for a chat completion request."""
        messages: list[ChatMessage] = []
        if system:
            messages.append(ChatMessage(role="system", content=system))
        messages.append(ChatMessage(role="user", content=text))
        return messages

    def chat(
        self,
        *,
        model: str,
        text: str,
        system: str | None = None,
    ) -> str:
        """Call ``POST /v1/chat/completions`` synchronously and return the reply.

        Used by the tools whose model is only served on the OpenAI-compatible
        Chat Completions endpoint (``qwen3-30b-a3b-fp8``); every other tool
        routes through :meth:`responses`.

        Args:
            model: ZeroGPU model identifier.
            text: The user message.
            system: Optional system message prepended to the conversation.

        Returns:
            The assistant message content of the first choice.
        """
        messages = self._chat_messages(text, system)
        try:
            response = self.sync_client.chat.create_chat_completion(
                model=model, messages=messages
            )
        except ParsingError as err:
            return self._recover_choice_text(err)
        except Exception as err:  # noqa: BLE001 - re-raised as mapped error
            raise self._map_error(err) from err
        return self._choice_text(response.choices)

    async def achat(
        self,
        *,
        model: str,
        text: str,
        system: str | None = None,
    ) -> str:
        """Async counterpart of :meth:`chat`."""
        messages = self._chat_messages(text, system)
        try:
            response = await self.async_client.chat.create_chat_completion(
                model=model, messages=messages
            )
        except ParsingError as err:
            return self._recover_choice_text(err)
        except Exception as err:  # noqa: BLE001 - re-raised as mapped error
            raise self._map_error(err) from err
        return self._choice_text(response.choices)

    # -- raw endpoints the SDK does not model ----------------------------------

    @staticmethod
    def _raw_options(timeout: float | None) -> dict[str, t.Any] | None:
        if timeout is None:
            return None
        return {"timeout_in_seconds": timeout}

    @staticmethod
    def _check(response: t.Any) -> t.Any:
        """Raise an :class:`ApiError` for a non-2xx raw response."""
        if 200 <= response.status_code < 300:
            return response
        try:
            body: t.Any = response.json()
        except ValueError:
            body = response.text
        raise ApiError(
            headers=dict(response.headers),
            status_code=response.status_code,
            body=body,
        )

    def _post(
        self, path: str, body: dict[str, t.Any], timeout: float | None = None
    ) -> t.Any:
        """POST ``body`` to ``/v1/<path>`` with the SDK's auth and base URL.

        The pinned SDK models only ``/responses`` and ``/chat/completions``
        with string message content. ``/systemone``, ``/audio/speech`` and
        file content parts go through its underlying HTTP client instead, so
        credentials, headers, and the base URL stay in one place.
        """
        http = self.sync_client._client_wrapper.httpx_client
        try:
            return self._check(
                http.request(
                    path,
                    method="POST",
                    json=body,
                    request_options=self._raw_options(timeout),  # type: ignore[arg-type]
                )
            )
        except Exception as err:  # noqa: BLE001 - re-raised as mapped error
            raise self._map_error(err) from err

    async def _apost(
        self, path: str, body: dict[str, t.Any], timeout: float | None = None
    ) -> t.Any:
        """Async counterpart of :meth:`_post`."""
        http = self.async_client._client_wrapper.httpx_client
        try:
            return self._check(
                await http.request(
                    path,
                    method="POST",
                    json=body,
                    request_options=self._raw_options(timeout),  # type: ignore[arg-type]
                )
            )
        except Exception as err:  # noqa: BLE001 - re-raised as mapped error
            raise self._map_error(err) from err

    @staticmethod
    def _json(response: t.Any) -> dict[str, t.Any]:
        try:
            data = response.json()
        except ValueError as err:
            raise ZeroGPUError("ZeroGPU returned a response that is not JSON.") from err
        if not isinstance(data, dict):
            raise ZeroGPUError("ZeroGPU returned an unexpected response shape.")
        return data

    @staticmethod
    def _systemone_body(
        model: str, state: t.Any, questions: dict[str, t.Any]
    ) -> dict[str, t.Any]:
        return {"model": model, "state": state, "questions": questions}

    def systemone(
        self, *, model: str, state: t.Any, questions: dict[str, t.Any]
    ) -> dict[str, t.Any]:
        """Call ``POST /v1/systemone`` and return the decoded response.

        The response carries ``answers`` keyed by question name and an
        input-only ``usage`` block (``output_tokens`` is always 0).
        """
        body = self._systemone_body(model, state, questions)
        return self._json(self._post("systemone", body))

    async def asystemone(
        self, *, model: str, state: t.Any, questions: dict[str, t.Any]
    ) -> dict[str, t.Any]:
        """Async counterpart of :meth:`systemone`."""
        body = self._systemone_body(model, state, questions)
        return self._json(await self._apost("systemone", body))

    @staticmethod
    def _file_body(model: str, file: str, filename: str | None) -> dict[str, t.Any]:
        part: dict[str, t.Any] = {"file_data": file}
        if filename:
            part["filename"] = filename
        return {
            "model": model,
            "messages": [{"role": "user", "content": [{"type": "file", "file": part}]}],
        }

    def chat_file(
        self,
        *,
        model: str,
        file: str,
        filename: str | None = None,
        timeout: float | None = None,
    ) -> str:
        """Send a document as a ``file`` content part on Chat Completions.

        Returns the assistant message content of the first choice.
        """
        body = self._file_body(model, file, filename)
        data = self._json(self._post("chat/completions", body, timeout))
        return self._choice_text(data.get("choices"))

    async def achat_file(
        self,
        *,
        model: str,
        file: str,
        filename: str | None = None,
        timeout: float | None = None,
    ) -> str:
        """Async counterpart of :meth:`chat_file`."""
        body = self._file_body(model, file, filename)
        data = self._json(await self._apost("chat/completions", body, timeout))
        return self._choice_text(data.get("choices"))

    @staticmethod
    def _speech_body(model: str, text: str, response_format: str) -> dict[str, t.Any]:
        return {"model": model, "input": text, "response_format": response_format}

    def speech(self, *, model: str, text: str, response_format: str = "mp3") -> bytes:
        """Call ``POST /v1/audio/speech`` and return the generated audio bytes."""
        body = self._speech_body(model, text, response_format)
        return self._post("audio/speech", body).content

    async def aspeech(
        self, *, model: str, text: str, response_format: str = "mp3"
    ) -> bytes:
        """Async counterpart of :meth:`speech`."""
        body = self._speech_body(model, text, response_format)
        return (await self._apost("audio/speech", body)).content
