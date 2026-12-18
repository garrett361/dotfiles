"""Route kind serving Gemini's API in front of any OpenAI-compatible chat endpoint."""

import argparse
import base64
import binascii
import contextlib
import fcntl
import hashlib
import hmac
import itertools
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
import uuid
import zlib
from collections.abc import Generator, Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from typing_extensions import override

from delegate.config import RouteConfig, Target, load_config, resolve_secret
from delegate.routes.base import Route, RouteBusy, RouteDown, RouteEnv, write_atomic
from delegate.routes.pricing import route_prices
from delegate.usage import Price

if TYPE_CHECKING:
    from http.client import HTTPResponse

Json = dict[str, Any]

KIND = "proxy"
CREDENTIAL_SOURCE = "ae4aa457e16ec67fdf828ec9e00749d869d2406f24b2cbbc4ccb6fab7d683d9d"
PRE_CREDENTIAL_SOURCES = (
    "bacc875aae4eba99e94757db086bf44f1121d43cd158259a03b5b8ef4e2cbb06",
    "ff9ec6c229b3c107550decfe6361762231382830237120950a700f47f836ad13",
)
MODULE = "delegate.routes.gemini_translator"
HOST = "127.0.0.1"
ORIGIN = "http://127.0.0.1"
PORT_BASE = 20000
PORT_SPAN = 20000
RECORDS = "routes"
START_TIMEOUT_S = 10.0
STOP_TIMEOUT_S = 5.0
HEALTH_TIMEOUT_S = 1.0
UPSTREAM_TIMEOUT_S = 600.0
POLL_S = 0.1
USER_AGENT = "dg-translator"
MODELS_PREFIX = "/v1beta/models/"
METHODS = ("generateContent", "streamGenerateContent")
SKIP_SIGNATURE_SENTINEL = "skip_thought_signature_validator"
SIGNATURE_FORMAT = "google-gemini-v1"
FINISH_REASONS = {
    "stop": "STOP",
    "tool_calls": "STOP",
    "length": "MAX_TOKENS",
    "content_filter": "SAFETY",
}
TOOL_CHOICE_MODES = {"AUTO": "auto", "VALIDATED": "auto", "ANY": "required", "NONE": "none"}
STATUS_NAMES = {
    400: "INVALID_ARGUMENT",
    401: "UNAUTHENTICATED",
    403: "PERMISSION_DENIED",
    404: "NOT_FOUND",
    429: "RESOURCE_EXHAUSTED",
    500: "INTERNAL",
    502: "UNAVAILABLE",
    503: "UNAVAILABLE",
    504: "DEADLINE_EXCEEDED",
}
GENERATION_PARAMS = {
    "maxOutputTokens": "max_tokens",
    "temperature": "temperature",
    "topP": "top_p",
    "topK": "top_k",
    "stopSequences": "stop",
    "seed": "seed",
    "presencePenalty": "presence_penalty",
    "frequencyPenalty": "frequency_penalty",
}
BUDGET_EFFORTS = ((2048, "low"), (8192, "medium"), (24576, "high"))
DYNAMIC_BUDGET = -1
HANDLED_GENERATION_KEYS = {
    *GENERATION_PARAMS,
    "thinkingConfig",
    "responseMimeType",
    "responseSchema",
    "responseJsonSchema",
    "candidateCount",
}


def log(event: str, **fields: object) -> None:
    pairs = " ".join(f"{key}={value}" for key, value in fields.items())
    print(f"{time.strftime('%H:%M:%S')} {event} {pairs}".rstrip(), file=sys.stderr, flush=True)


def default_port(uid: int, name: str) -> int:
    """A port of this user's own for this route, so users on one host do not collide."""
    return PORT_BASE + zlib.crc32(f"{uid}:{name}".encode()) % PORT_SPAN


def free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((HOST, port))
        except OSError:
            return False
    return True


def any_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((HOST, 0))
        return probe.getsockname()[1]


def fingerprint(
    config: RouteConfig, environ: Mapping[str, str], source: str = CREDENTIAL_SOURCE
) -> str:
    """A digest of the configuration served by the translator."""
    shape = {
        "source": source,
        "upstream": config.upstream,
        "key_env": config.api_key_env,
        "headers": dict(sorted(config.headers.items())),
        "models": dict(sorted(config.models.items())),
    }
    if source == CREDENTIAL_SOURCE:
        shape["credential"] = environ.get(config.api_key_env) if config.api_key_env else None
    return hashlib.sha256(json.dumps(shape, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True, kw_only=True, slots=True)
class Record:
    """A started translator: its pid, the port it serves and what it serves."""

    pid: int
    port: int
    fingerprint: str


class UpstreamError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def gemini_error(status: int, message: str) -> Json:
    return {
        "error": {
            "code": status,
            "message": message,
            "status": STATUS_NAMES.get(status, "UNKNOWN"),
        }
    }


def lowercase_schema_types(schema: object) -> object:
    if isinstance(schema, list):
        return [lowercase_schema_types(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    return {
        key: value.lower()
        if key == "type" and isinstance(value, str)
        else lowercase_schema_types(value)
        for key, value in schema.items()
    }


def openai_tools(gemini_tools: list[Json]) -> list[Json]:
    tools: list[Json] = []
    for tool in gemini_tools:
        if unsupported := set(tool) - {"functionDeclarations"}:
            log("tools_dropped", kinds=",".join(sorted(unsupported)))
        for declaration in tool.get("functionDeclarations", []):
            schema = declaration.get("parametersJsonSchema") or lowercase_schema_types(
                declaration.get("parameters") or {"type": "object", "properties": {}}
            )
            fields = schema if isinstance(schema, dict) else {}
            parameters = {key: value for key, value in fields.items() if key != "$schema"}
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": declaration["name"],
                        "description": declaration.get("description", ""),
                        "parameters": parameters,
                    },
                }
            )
    return tools


def openai_tool_choice(tool_config: Json) -> str | Json | None:
    calling = tool_config.get("functionCallingConfig", {})
    choice = TOOL_CHOICE_MODES.get(calling.get("mode", ""))
    allowed = calling.get("allowedFunctionNames") or []
    if choice == "required" and len(allowed) == 1:
        return {"type": "function", "function": {"name": allowed[0]}}
    return choice


def media_part(part: Json) -> Json | None:
    inline = part.get("inlineData")
    if inline and inline.get("mimeType", "").startswith("image/"):
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{inline['mimeType']};base64,{inline['data']}"},
        }
    if inline or "fileData" in part:
        mime = (inline or part["fileData"]).get("mimeType", "unknown")
        log("attachment_dropped", mime=mime)
        return {"type": "text", "text": f"[{mime} attachment omitted]"}
    return None


def user_content(parts: list[Json]) -> str | list[Json] | None:
    items: list[Json] = []
    for part in parts:
        if "text" in part:
            items.append({"type": "text", "text": part["text"]})
        elif media := media_part(part):
            items.append(media)
    if not items:
        return None
    if len(items) == 1 and items[0]["type"] == "text":
        return str(items[0]["text"])
    return items


def unwrap_signature(wrapped: str | None) -> str | None:
    if not wrapped:
        return None
    try:
        signature = base64.b64decode(wrapped, validate=True).decode()
    except (binascii.Error, UnicodeDecodeError):
        log("signature_dropped")
        return None
    return None if signature == SKIP_SIGNATURE_SENTINEL else signature


class MessageBuilder:
    """Converts Gemini contents to OpenAI chat messages, pairing tool calls and results by id."""

    def __init__(self) -> None:
        self.messages: list[Json] = []
        self.unanswered_call_ids: dict[str, list[str]] = {}

    def add_system(self, instruction: Json | None) -> None:
        parts = (instruction or {}).get("parts", [])
        text = "\n".join(part["text"] for part in parts if "text" in part)
        if text:
            self.messages.append({"role": "system", "content": text})

    def add_content(self, content: Json) -> None:
        parts = [part for part in content.get("parts", []) if not part.get("thought")]
        responses = [part["functionResponse"] for part in parts if "functionResponse" in part]
        others = [part for part in parts if "functionResponse" not in part]
        if content.get("role") == "model":
            self.add_assistant(others)
            self.add_tool_results(responses)
        else:
            self.add_tool_results(responses)
            if (value := user_content(others)) is not None:
                self.messages.append({"role": "user", "content": value})

    def add_assistant(self, parts: list[Json]) -> None:
        text = "".join(part.get("text", "") for part in parts if "functionCall" not in part)
        tool_calls: list[Json] = []
        details: list[Json] = []
        for part in parts:
            if "functionCall" not in part:
                continue
            call = part["functionCall"]
            call_id = call.get("id") or f"call_{uuid.uuid4().hex}"
            self.unanswered_call_ids.setdefault(call["name"], []).append(call_id)
            tool_calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": call["name"],
                        "arguments": json.dumps(call.get("args", {})),
                    },
                }
            )
            signature = unwrap_signature(part.get("thoughtSignature"))
            if signature:
                details.append(
                    {
                        "type": "reasoning.encrypted",
                        "data": signature,
                        "format": SIGNATURE_FORMAT,
                        "id": call_id,
                        "index": len(details),
                    }
                )
        if not text and not tool_calls:
            return
        message: Json = {"role": "assistant", "content": text or None}
        if tool_calls:
            message["tool_calls"] = tool_calls
        if details:
            message["reasoning_details"] = details
        self.messages.append(message)

    def add_tool_results(self, responses: list[Json]) -> None:
        media: list[Json] = []
        for response in responses:
            pending = self.unanswered_call_ids.get(response["name"], [])
            call_id = response.get("id") or (pending[0] if pending else f"call_{uuid.uuid4().hex}")
            if call_id in pending:
                pending.remove(call_id)
            self.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps(response.get("response", {}), ensure_ascii=False),
                }
            )
            media.extend(item for part in response.get("parts", []) if (item := media_part(part)))
        if media:
            self.messages.append({"role": "user", "content": media})


def budget_effort(budget: object) -> str | None:
    """The reasoning effort closest to a Gemini thinking budget."""
    if type(budget) is not int:
        return None
    if budget == DYNAMIC_BUDGET:
        return "high"
    if budget < 0:
        return None
    if budget == 0:
        return "none"
    return next((effort for limit, effort in BUDGET_EFFORTS if budget <= limit), "xhigh")


def apply_generation_config(payload: Json, config: Json) -> None:
    for gemini_key, openai_key in GENERATION_PARAMS.items():
        if gemini_key in config:
            payload[openai_key] = config[gemini_key]
    thinking = config.get("thinkingConfig", {})
    if level := thinking.get("thinkingLevel"):
        payload["reasoning_effort"] = str(level).lower()
    elif (effort := budget_effort(thinking.get("thinkingBudget"))) is not None:
        payload["reasoning_effort"] = effort
    if config.get("responseMimeType") == "application/json":
        schema = config.get("responseJsonSchema") or config.get("responseSchema")
        payload["response_format"] = (
            {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": lowercase_schema_types(schema)},
            }
            if schema
            else {"type": "json_object"}
        )
    if ignored := set(config) - HANDLED_GENERATION_KEYS:
        log("generation_keys_ignored", keys=",".join(sorted(ignored)))


def openai_request(upstream_model: str, body: Json, stream: bool) -> Json:
    builder = MessageBuilder()
    builder.add_system(body.get("systemInstruction"))
    for content in body.get("contents", []):
        builder.add_content(content)
    payload: Json = {"model": upstream_model, "messages": builder.messages, "stream": stream}
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if tools := openai_tools(body.get("tools", [])):
        payload["tools"] = tools
        if (choice := openai_tool_choice(body.get("toolConfig", {}))) is not None:
            payload["tool_choice"] = choice
    apply_generation_config(payload, body.get("generationConfig", {}))
    return payload


def parse_arguments(arguments: str, name: str) -> Json:
    try:
        parsed = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        log("tool_arguments_invalid", tool=name)
        return {}
    return parsed if isinstance(parsed, dict) else {"value": parsed}


def signatures_by_call_id(details: Iterable[Json]) -> dict[str | None, str]:
    return {
        detail.get("id"): detail["data"]
        for detail in details
        if detail.get("type") == "reasoning.encrypted" and detail.get("data")
    }


def function_call_parts(tool_calls: list[Json], details: list[Json]) -> list[Json]:
    signatures = signatures_by_call_id(details)
    unmatched_signature = signatures.get(None)
    parts: list[Json] = []
    for position, call in enumerate(tool_calls):
        function = call.get("function", {})
        name = function.get("name", "")
        part: Json = {
            "functionCall": {
                "id": call.get("id"),
                "name": name,
                "args": parse_arguments(function.get("arguments", ""), name),
            }
        }
        signature = signatures.get(call.get("id")) or (
            unmatched_signature if position == 0 else None
        )
        if signature:
            part["thoughtSignature"] = base64.b64encode(signature.encode()).decode()
        parts.append(part)
    return parts


def usage_metadata(usage: Json | None) -> Json:
    if not usage:
        return {}
    prompt = usage.get("prompt_tokens", 0)
    completion = usage.get("completion_tokens", 0)
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    metadata: Json = {
        "promptTokenCount": prompt,
        "candidatesTokenCount": max(completion - (reasoning or 0), 0),
        "totalTokenCount": usage.get("total_tokens", prompt + completion),
    }
    if usage.get("cost") is not None:
        metadata["cost"] = usage["cost"]
    if reasoning is not None:
        metadata["thoughtsTokenCount"] = reasoning
    if cached:
        metadata["cachedContentTokenCount"] = cached
    return metadata


def candidate(parts: list[Json], finish_reason: str | None = None) -> Json:
    result: Json = {"content": {"role": "model", "parts": parts}, "index": 0}
    if finish_reason:
        result["finishReason"] = FINISH_REASONS.get(finish_reason, "OTHER")
    return result


def gemini_response(response: Json, include_thoughts: bool) -> Json:
    choice = response["choices"][0]
    message = choice.get("message", {})
    parts: list[Json] = []
    reasoning = message.get("reasoning") or message.get("reasoning_content")
    if reasoning and include_thoughts:
        parts.append({"text": reasoning, "thought": True})
    if message.get("content"):
        parts.append({"text": message["content"]})
    calls = message.get("tool_calls") or []
    parts.extend(function_call_parts(calls, message.get("reasoning_details") or []))
    return {
        "candidates": [candidate(parts, choice.get("finish_reason") or "stop")],
        "usageMetadata": usage_metadata(response.get("usage")),
        "modelVersion": response.get("model"),
        "responseId": response.get("id"),
    }


def sse_payloads(lines: Iterable[bytes]) -> Iterator[Json]:
    for raw_line in lines:
        line = raw_line.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        data = line.removeprefix("data:").strip()
        if data == "[DONE]":
            return
        chunk = json.loads(data)
        if "error" in chunk:
            error = chunk["error"]
            raise UpstreamError(int(error.get("code") or 500), json.dumps(error))
        yield chunk


def gemini_stream(lines: Iterable[bytes], include_thoughts: bool) -> Iterator[Json]:
    calls: dict[int, Json] = {}
    details: list[Json] = []
    finish_reason: str | None = None
    usage: Json | None = None
    model_reported = None
    for chunk in sse_payloads(lines):
        usage = chunk.get("usage") or usage
        model_reported = chunk.get("model") or model_reported
        for choice in chunk.get("choices", []):
            delta = choice.get("delta") or {}
            parts: list[Json] = []
            reasoning = delta.get("reasoning") or delta.get("reasoning_content")
            if reasoning and include_thoughts:
                parts.append({"text": reasoning, "thought": True})
            if delta.get("content"):
                parts.append({"text": delta["content"]})
            for position, fragment in enumerate(delta.get("tool_calls") or []):
                call = calls.setdefault(
                    fragment.get("index", position),
                    {"id": None, "function": {"name": "", "arguments": ""}},
                )
                call["id"] = fragment.get("id") or call["id"]
                function = fragment.get("function") or {}
                call["function"]["name"] += function.get("name") or ""
                call["function"]["arguments"] += function.get("arguments") or ""
            details.extend(delta.get("reasoning_details") or [])
            finish_reason = choice.get("finish_reason") or finish_reason
            if parts:
                yield {"candidates": [candidate(parts)]}
    ordered_calls = [calls[index] for index in sorted(calls)]
    final = candidate(function_call_parts(ordered_calls, details), finish_reason or "stop")
    yield {
        "candidates": [final],
        "usageMetadata": usage_metadata(usage),
        "modelVersion": model_reported,
    }


class Upstream:
    """The OpenAI-compatible chat endpoint, with the route's key and extra headers."""

    def __init__(self, base_url: str, api_key: str, headers: Mapping[str, str]) -> None:
        self.url = f"{base_url.rstrip('/')}/chat/completions"
        self.headers = {
            **headers,
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        }

    def post(self, payload: Json) -> "HTTPResponse":
        import urllib.error
        import urllib.request

        request = urllib.request.Request(
            self.url, data=json.dumps(payload).encode(), headers=self.headers, method="POST"
        )
        try:
            response: HTTPResponse = urllib.request.urlopen(request, timeout=UPSTREAM_TIMEOUT_S)
        except urllib.error.HTTPError as error:
            raise UpstreamError(error.code, error.read().decode("utf-8", "replace")) from error
        except urllib.error.URLError as error:
            raise UpstreamError(502, str(error.reason)) from error
        return response


class TranslatorServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self, address: tuple[str, int], route: "GeminiTranslatorRoute", upstream: Upstream
    ) -> None:
        self.route = route
        self.config = route.config
        self.upstream = upstream
        self.local_key = route.local_key() or ""
        super().__init__(address, Handler)

    @override
    def service_actions(self) -> None:
        with (
            contextlib.suppress(BlockingIOError),
            self.route.locked(fcntl.LOCK_EX | fcntl.LOCK_NB),
            self.route.key_path.open() as key,
        ):
            fcntl.flock(key, fcntl.LOCK_EX | fcntl.LOCK_NB)
            record = self.route.record()
            if record is not None and record.pid == os.getpid():
                self.route.record_path.unlink()
            sys.exit(0)


class Handler(BaseHTTPRequestHandler):
    """Gemini's generateContent and streamGenerateContent, answered through the upstream."""

    server_version = USER_AGENT

    @property
    def translator(self) -> TranslatorServer:
        return cast("TranslatorServer", self.server)

    @override
    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        if self.path == "/health":
            health = {"status": "ok", "route": self.translator.config.name, "pid": os.getpid()}
            self.send_json(200, health)
        else:
            log("unhandled", method="GET", path=self.path)
            self.send_json(404, gemini_error(404, f"unhandled path {self.path}"))

    def do_POST(self) -> None:
        path, _, query = self.path.partition("?")
        if not self.authorized(query):
            self.send_json(401, gemini_error(401, "unauthenticated"))
            return
        model, _, method = path.removeprefix(MODELS_PREFIX).rpartition(":")
        if not path.startswith(MODELS_PREFIX) or method not in METHODS:
            log("unhandled", method="POST", path=path)
            self.send_json(404, gemini_error(404, f"unhandled path {path}"))
            return
        target = self.translator.config.models.get(model)
        if target is None:
            log("unmapped", model=model)
            self.send_json(404, gemini_error(404, f"unmapped model {model}"))
            return
        stream = method == "streamGenerateContent"
        try:
            body = json.loads(self.read_body())
            thinking = body.get("generationConfig", {}).get("thinkingConfig", {})
            include_thoughts = bool(thinking.get("includeThoughts"))
            payload = openai_request(target, body, stream)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            self.send_json(400, gemini_error(400, "invalid_request"))
            return
        started = time.monotonic()
        status = 200
        try:
            with self.translator.upstream.post(payload) as response:
                if stream:
                    self.stream_back(gemini_stream(response, include_thoughts))
                else:
                    self.send_json(200, gemini_response(json.load(response), include_thoughts))
        except UpstreamError as error:
            status = error.status
            log("upstream_error", status=error.status)
            self.send_error_after_headers(error.status, error.message)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            status = 502
            self.send_error_after_headers(502, "invalid_response")
        except (BrokenPipeError, ConnectionResetError):
            status = 499
        seconds = f"{time.monotonic() - started:.1f}"
        log(method, model=model, upstream=target, status=status, s=seconds)

    def authorized(self, query: str) -> bool:
        params = dict(item.partition("=")[::2] for item in query.split("&") if item)
        supplied = self.headers.get("x-goog-api-key") or params.get("key", "")
        return bool(self.translator.local_key) and hmac.compare_digest(
            supplied.encode(), self.translator.local_key.encode()
        )

    def read_body(self) -> bytes:
        if "chunked" not in self.headers.get("Transfer-Encoding", "").lower():
            return self.rfile.read(int(self.headers.get("Content-Length", 0)))
        chunks = []
        while size := int(self.rfile.readline().split(b";")[0].strip(), 16):
            chunks.append(self.rfile.read(size))
            self.rfile.readline()
        self.rfile.readline()
        return b"".join(chunks)

    def send_json(self, status: int, data: Json) -> None:
        encoded = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def stream_back(self, chunks: Iterator[Json]) -> None:
        first = next(chunks)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.headers_sent = True
        for chunk in itertools.chain([first], chunks):
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\r\n\r\n")
            self.wfile.flush()

    def send_error_after_headers(self, status: int, message: str) -> None:
        if getattr(self, "headers_sent", False):
            line = b"data: " + json.dumps(gemini_error(status, message)).encode() + b"\r\n\r\n"
            self.wfile.write(line)
            self.wfile.flush()
        else:
            self.send_json(status, gemini_error(status, message))


def read_health(port: int) -> Json | None:
    """The /health answer on port, or None when nothing answers there."""
    import urllib.error
    import urllib.request

    try:
        url = f"{ORIGIN}:{port}/health"
        with urllib.request.urlopen(url, timeout=HEALTH_TIMEOUT_S) as response:
            found = json.load(response)
    except (OSError, ValueError, urllib.error.URLError):
        return None
    return found if isinstance(found, dict) else None


class GeminiTranslatorRoute(Route):
    """A local translator dg starts and stops: Gemini in, the route's chat endpoint out."""

    kind = KIND

    def __init__(
        self,
        config: RouteConfig,
        state: Path,
        uid: int | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self.environ = dict(os.environ if environ is None else environ)
        self.config = config
        self.name = config.name
        self.folder = state / RECORDS
        self.uid = os.getuid() if uid is None else uid

    @override
    def prices(self) -> dict[str, Price]:
        prices = route_prices(self.config, self.environ, self.folder.parent)
        return prices | {
            local: prices[upstream]
            for local, upstream in self.config.models.items()
            if upstream in prices
        }

    @property
    def record_path(self) -> Path:
        return self.folder / f"{self.name}.json"

    @property
    def key_path(self) -> Path:
        return self.folder / f"{self.name}.key"

    @property
    def log_path(self) -> Path:
        return self.folder / f"{self.name}.log"

    def record(self) -> Record | None:
        from pydantic import TypeAdapter

        try:
            return TypeAdapter(Record).validate_json(self.record_path.read_bytes())
        except (OSError, ValueError):
            return None

    def running(self) -> Record | None:
        """The recorded translator, if its port answers with its pid and this route's name."""
        found = self.record()
        if found is None:
            return None
        health = read_health(found.port)
        if health is None or health.get("pid") != found.pid or health.get("route") != self.name:
            return None
        return found

    def port(self) -> int:
        found = self.record()
        return found.port if found is not None else default_port(self.uid, self.name)

    def local_key(self) -> str | None:
        with contextlib.suppress(OSError):
            return self.key_path.read_text().strip() or None
        return None

    @override
    def env(self, target: Target) -> RouteEnv:
        return RouteEnv(base_url=f"{ORIGIN}:{self.port()}", api_key=self.local_key())

    @contextlib.contextmanager
    def locked(self, flags: int = fcntl.LOCK_EX) -> Generator[None]:
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (self.folder / f"{self.name}.lock").open("a") as lock:
            fcntl.flock(lock, flags)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    @override
    def start(self) -> None:
        with self.locked():
            self.start_locked()
            self.client = self.key_path.open()
            fcntl.flock(self.client, fcntl.LOCK_SH)

    def matches_legacy(self, current: Record) -> bool:
        import psutil

        key = self.config.api_key_env
        if not key or not any(
            current.fingerprint == fingerprint(self.config, self.environ, source)
            for source in PRE_CREDENTIAL_SOURCES
        ):
            return False
        try:
            return psutil.Process(current.pid).environ()[key] == self.environ[key]
        except (psutil.Error, OSError, KeyError):
            return False

    def start_locked(self, retries: int = 3) -> None:
        """Start the translator unless one serving this config already runs; record it."""
        current = self.running()
        identity = fingerprint(self.config, self.environ)
        if current is not None and (
            current.fingerprint == identity or self.matches_legacy(current)
        ):
            return
        previous = self.record()
        if current is not None:
            if threads := self.active_threads():
                raise RouteBusy(self.name, threads)
            try:
                with self.key_path.open("a") as key:
                    fcntl.flock(key, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RouteBusy(self.name, threads) from error
            if not self.stop_locked():
                raise RouteDown("stop_failed")
        if self.local_key() is None:
            write_atomic(self.key_path, secrets.token_hex(32))
        preferred = previous.port if previous is not None else default_port(self.uid, self.name)
        port = preferred if free(preferred) else any_free_port()
        argv = [sys.executable, "-m", MODULE, "serve", self.name, "--port", str(port)]
        argv += ["--state", str(self.folder.parent)]
        with self.log_path.open("a") as log_file:
            process = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=self.environ,
            )
        deadline = time.monotonic() + START_TIMEOUT_S
        while time.monotonic() < deadline and process.poll() is None:
            health = read_health(port)
            if (
                health is not None
                and health.get("pid") == process.pid
                and health.get("route") == self.name
            ):
                record = Record(pid=process.pid, port=port, fingerprint=identity)
                write_atomic(self.record_path, json.dumps(asdict(record)))
                return
            time.sleep(POLL_S)
        timed_out = process.poll() is None
        if timed_out:
            process.kill()
        process.wait()
        if retries and not free(port):
            return self.start_locked(retries - 1)
        cause = "timeout" if timed_out else f"exit={process.returncode}"
        raise RouteDown(f"{cause} log={self.log_path}")

    def stop_locked(self) -> bool:
        import psutil

        current = self.running()
        if current is None:
            self.record_path.unlink(missing_ok=True)
            return False
        try:
            process = psutil.Process(current.pid)
            for sig in (signal.SIGTERM, signal.SIGKILL):
                process.send_signal(sig)
                try:
                    process.wait(timeout=STOP_TIMEOUT_S)
                except psutil.TimeoutExpired:
                    continue
                self.record_path.unlink(missing_ok=True)
                return True
        except psutil.NoSuchProcess:
            self.record_path.unlink(missing_ok=True)
            return True
        except psutil.AccessDenied:
            return False
        return False


def serve(name: str, port: int, state: Path) -> int:
    """Serve one configured route until killed; the config and key come from the environment."""
    config = load_config().routes.get(name)
    if config is None or config.upstream is None or config.api_key_env is None:
        log("unconfigured", route=name)
        return 2
    route = GeminiTranslatorRoute(config, state)
    api_key = resolve_secret(config.api_key_env).get_secret_value()
    upstream = Upstream(config.upstream, api_key, config.headers)
    with TranslatorServer((HOST, port), route, upstream) as server:
        log("listening", route=name, port=port)
        signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(0))
        server.serve_forever()
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog=MODULE)
    parser.add_argument("command", choices=("serve",))
    parser.add_argument("route")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--state", type=Path, required=True)
    args = parser.parse_args(argv)
    return serve(args.route, args.port, args.state)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
