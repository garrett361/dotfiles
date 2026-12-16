"""Serve the Gemini generateContent API on localhost by translating to Prime Inference's OpenAI chat API."""

import argparse
import base64
import binascii
import hashlib
import hmac
import itertools
import json
import os
import secrets
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from http.client import HTTPResponse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

Json = dict[str, Any]

HOST = "127.0.0.1"
DEFAULT_UPSTREAM = "https://api.pinference.ai/api/v1"
MODELS_PREFIX = "/v1beta/models/"
MODEL_ALIASES = {"gemini-3.1-pro": "google/gemini-3.1-pro-preview"}
SKIP_SIGNATURE_SENTINEL = "skip_thought_signature_validator"
SIGNATURE_FORMAT = "google-gemini-v1"
FINISH_REASONS = {
    "stop": "STOP",
    "tool_calls": "STOP",
    "length": "MAX_TOKENS",
    "content_filter": "SAFETY",
}
TOOL_CHOICE_MODES = {
    "AUTO": "auto",
    "VALIDATED": "auto",
    "ANY": "required",
    "NONE": "none",
}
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
HANDLED_GENERATION_KEYS = {
    *GENERATION_PARAMS,
    "thinkingConfig",
    "responseMimeType",
    "responseSchema",
    "responseJsonSchema",
    "candidateCount",
}


def log(message: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {message}", file=sys.stderr, flush=True)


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


def upstream_model(model: str) -> str:
    return MODEL_ALIASES.get(model, model if "/" in model else f"google/{model}")


def lowercase_schema_types(schema: Any) -> Any:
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
            log(f"dropping unsupported tool types: {sorted(unsupported)}")
        for declaration in tool.get("functionDeclarations", []):
            schema = declaration.get("parametersJsonSchema") or lowercase_schema_types(
                declaration.get("parameters") or {"type": "object", "properties": {}}
            )
            parameters = {
                key: value for key, value in schema.items() if key != "$schema"
            }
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
        log(f"replacing unsupported attachment of type {mime} with a placeholder")
        return {"type": "text", "text": f"[attachment of type {mime} omitted]"}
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
        log("dropping a thoughtSignature this shim did not issue")
        return None
    return None if signature == SKIP_SIGNATURE_SENTINEL else signature


class MessageBuilder:
    """Converts Gemini contents to OpenAI chat messages, pairing tool calls and results by id."""

    def __init__(self) -> None:
        self.messages: list[Json] = []
        self.unanswered_call_ids: dict[str, list[str]] = {}

    def add_system(self, instruction: Json | None) -> None:
        text = "\n".join(
            part["text"]
            for part in (instruction or {}).get("parts", [])
            if "text" in part
        )
        if text:
            self.messages.append({"role": "system", "content": text})

    def add_content(self, content: Json) -> None:
        parts = [part for part in content.get("parts", []) if not part.get("thought")]
        responses = [
            part["functionResponse"] for part in parts if "functionResponse" in part
        ]
        others = [part for part in parts if "functionResponse" not in part]
        if content.get("role") == "model":
            self.add_assistant(others)
            self.add_tool_results(responses)
        else:
            self.add_tool_results(responses)
            if (content_value := user_content(others)) is not None:
                self.messages.append({"role": "user", "content": content_value})

    def add_assistant(self, parts: list[Json]) -> None:
        text = "".join(
            part.get("text", "") for part in parts if "functionCall" not in part
        )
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
            call_id = response.get("id") or (
                pending[0] if pending else f"call_{uuid.uuid4().hex}"
            )
            if call_id in pending:
                pending.remove(call_id)
            self.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps(
                        response.get("response", {}), ensure_ascii=False
                    ),
                }
            )
            media.extend(
                item for part in response.get("parts", []) if (item := media_part(part))
            )
        if media:
            self.messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Attachments returned by the tool calls above:",
                        },
                        *media,
                    ],
                }
            )


def apply_generation_config(payload: Json, config: Json) -> None:
    for gemini_key, openai_key in GENERATION_PARAMS.items():
        if gemini_key in config:
            payload[openai_key] = config[gemini_key]
    thinking = config.get("thinkingConfig", {})
    if level := thinking.get("thinkingLevel"):
        payload["reasoning_effort"] = str(level).lower()
    elif thinking.get("thinkingBudget") == 0:
        payload["reasoning_effort"] = "none"
    if config.get("responseMimeType") == "application/json":
        schema = config.get("responseJsonSchema") or config.get("responseSchema")
        payload["response_format"] = (
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "response",
                    "schema": lowercase_schema_types(schema),
                },
            }
            if schema
            else {"type": "json_object"}
        )
    if ignored := set(config) - HANDLED_GENERATION_KEYS:
        log(f"ignoring generationConfig keys: {sorted(ignored)}")


def openai_request(model: str, body: Json, stream: bool) -> Json:
    builder = MessageBuilder()
    builder.add_system(body.get("systemInstruction"))
    for content in body.get("contents", []):
        builder.add_content(content)
    payload: Json = {
        "model": upstream_model(model),
        "messages": builder.messages,
        "stream": stream,
    }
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
        log(f"tool call {name} returned invalid JSON arguments: {arguments[:200]!r}")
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
    reasoning = (usage.get("completion_tokens_details") or {}).get(
        "reasoning_tokens"
    ) or 0
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    metadata: Json = {
        "promptTokenCount": prompt,
        "candidatesTokenCount": max(completion - reasoning, 0),
        "totalTokenCount": usage.get("total_tokens", prompt + completion),
    }
    if reasoning:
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
    parts.extend(
        function_call_parts(
            message.get("tool_calls") or [], message.get("reasoning_details") or []
        )
    )
    return {
        "candidates": [candidate(parts, choice.get("finish_reason") or "stop")],
        "usageMetadata": usage_metadata(response.get("usage")),
        "modelVersion": response.get("model"),
        "responseId": response.get("id"),
    }


def sse_payloads(stream: HTTPResponse) -> Iterator[Json]:
    for raw_line in stream:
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


def gemini_stream(stream: HTTPResponse, include_thoughts: bool) -> Iterator[Json]:
    calls: dict[int, Json] = {}
    details: list[Json] = []
    finish_reason: str | None = None
    usage: Json | None = None
    for chunk in sse_payloads(stream):
        usage = chunk.get("usage") or usage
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
    yield {
        "candidates": [
            candidate(
                function_call_parts(ordered_calls, details), finish_reason or "stop"
            )
        ],
        "usageMetadata": usage_metadata(usage),
    }


class Upstream:
    def __init__(self, base_url: str, api_key: str, team_id: str | None) -> None:
        self.url = f"{base_url.rstrip('/')}/chat/completions"
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "agy-prime-shim",
        }
        if team_id:
            self.headers["X-Prime-Team-ID"] = team_id

    def post(self, payload: Json) -> HTTPResponse:
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode(),
            headers=self.headers,
            method="POST",
        )
        try:
            response: HTTPResponse = urllib.request.urlopen(request, timeout=600)
        except urllib.error.HTTPError as error:
            raise UpstreamError(
                error.code, error.read().decode("utf-8", "replace")
            ) from error
        except urllib.error.URLError as error:
            raise UpstreamError(
                502, f"cannot reach {self.url}: {error.reason}"
            ) from error
        return response


class Dumper:
    def __init__(self, directory: Path | None) -> None:
        self.directory = directory
        self.counter = itertools.count()
        if directory:
            directory.mkdir(parents=True, exist_ok=True)

    def prefix(self) -> str | None:
        return (
            f"{time.strftime('%Y%m%d-%H%M%S')}-{next(self.counter):04d}"
            if self.directory
            else None
        )

    def write(self, prefix: str | None, name: str, data: Any) -> None:
        if self.directory and prefix:
            (self.directory / f"{prefix}-{name}.json").write_text(
                json.dumps(data, indent=1, ensure_ascii=False)
            )


class Handler(BaseHTTPRequestHandler):
    server_version = "agy-prime-shim"
    upstream: Upstream
    local_key: str
    dumper: Dumper
    fingerprint: str

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        if self.path == "/health":
            self.send_json(
                200,
                {"status": "ok", "fingerprint": self.fingerprint, "pid": os.getpid()},
            )
        else:
            log(f"unhandled GET {self.path}")
            self.send_json(404, gemini_error(404, f"unhandled path {self.path}"))

    def do_POST(self) -> None:
        path, _, query = self.path.partition("?")
        if not self.authorized(query):
            self.send_json(401, gemini_error(401, "missing or wrong local API key"))
            return
        model, _, method = path.removeprefix(MODELS_PREFIX).rpartition(":")
        if not path.startswith(MODELS_PREFIX) or method not in (
            "generateContent",
            "streamGenerateContent",
        ):
            log(f"unhandled POST {self.path}")
            self.send_json(404, gemini_error(404, f"unhandled path {path}"))
            return
        body = json.loads(self.read_body())
        stream = method == "streamGenerateContent"
        include_thoughts = bool(
            body.get("generationConfig", {})
            .get("thinkingConfig", {})
            .get("includeThoughts")
        )
        payload = openai_request(model, body, stream)
        prefix = self.dumper.prefix()
        self.dumper.write(prefix, "gemini-request", body)
        self.dumper.write(prefix, "openai-request", payload)
        started = time.monotonic()
        status = 200
        try:
            with self.upstream.post(payload) as response:
                if stream:
                    self.stream_back(gemini_stream(response, include_thoughts), prefix)
                else:
                    result = gemini_response(json.load(response), include_thoughts)
                    self.dumper.write(prefix, "gemini-response", result)
                    self.send_json(200, result)
        except UpstreamError as error:
            status = error.status
            self.dumper.write(
                prefix, "error", {"status": error.status, "message": error.message}
            )
            log(f"upstream error {error.status}: {error.message[:2000]}")
            self.send_error_after_headers(error.status, error.message)
        except (BrokenPipeError, ConnectionResetError):
            status = 499
        log(
            f"{method} {model} -> {payload['model']} {status} {time.monotonic() - started:.1f}s msgs={len(payload['messages'])}"
        )

    def authorized(self, query: str) -> bool:
        supplied = self.headers.get("x-goog-api-key") or dict(
            item.partition("=")[::2] for item in query.split("&") if item
        ).get("key", "")
        return hmac.compare_digest(supplied.encode(), self.local_key.encode())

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

    def stream_back(self, chunks: Iterator[Json], prefix: str | None) -> None:
        sent: list[Json] = []
        first = next(chunks)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.headers_sent = True
        for chunk in itertools.chain([first], chunks):
            sent.append(chunk)
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\r\n\r\n")
            self.wfile.flush()
        self.dumper.write(prefix, "gemini-stream", sent)

    def send_error_after_headers(self, status: int, message: str) -> None:
        if getattr(self, "headers_sent", False):
            self.wfile.write(
                b"data: "
                + json.dumps(gemini_error(status, message)).encode()
                + b"\r\n\r\n"
            )
            self.wfile.flush()
        else:
            self.send_json(status, gemini_error(status, message))


@dataclass(frozen=True)
class Config:
    port: int
    state_dir: Path
    upstream: str
    api_key: str
    team_id: str
    dump_dir: str

    @classmethod
    def from_env(cls, port: int, state_dir: Path) -> "Config":
        api_key = os.environ.get("PRIME_API_KEY")
        if not api_key:
            sys.exit("agy-prime: PRIME_API_KEY is not set")
        return cls(
            port=port,
            state_dir=state_dir,
            upstream=os.environ.get("PRIME_INFERENCE_URL", DEFAULT_UPSTREAM),
            api_key=api_key,
            team_id=os.environ.get("PRIME_TEAM_ID", ""),
            dump_dir=os.environ.get("AGY_PRIME_DUMP_DIR", ""),
        )

    @property
    def url(self) -> str:
        return f"http://{HOST}:{self.port}"

    @property
    def key_file(self) -> Path:
        return self.state_dir / "local_key"

    @property
    def log_file(self) -> Path:
        return self.state_dir / "shim.log"

    def fingerprint(self) -> str:
        digest = hashlib.sha256(Path(__file__).read_bytes())
        for value in (self.upstream, self.api_key, self.team_id, self.dump_dir):
            digest.update(b"\0" + value.encode())
        return digest.hexdigest()


def serve(config: Config) -> None:
    Handler.upstream = Upstream(config.upstream, config.api_key, config.team_id or None)
    Handler.local_key = config.key_file.read_text().strip()
    Handler.dumper = Dumper(Path(config.dump_dir) if config.dump_dir else None)
    Handler.fingerprint = config.fingerprint()
    server = ThreadingHTTPServer((HOST, config.port), Handler)
    log(f"listening on {config.url}, upstream {config.upstream}")
    server.serve_forever()


def read_health(config: Config) -> Json | None:
    try:
        with urllib.request.urlopen(f"{config.url}/health", timeout=1) as response:
            health: Json = json.load(response)
    except (urllib.error.HTTPError, json.JSONDecodeError):
        sys.exit(
            f"agy-prime: port {config.port} is taken by another server; set AGY_PRIME_PORT"
        )
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        return None
    return health


def wait_for(condition: Callable[[], bool], failure: str) -> None:
    deadline = time.monotonic() + 5
    while not condition():
        if time.monotonic() > deadline:
            sys.exit(f"agy-prime: {failure}")
        time.sleep(0.1)


def ensure(config: Config) -> None:
    config.state_dir.mkdir(parents=True, exist_ok=True)
    if not config.key_file.exists():
        with os.fdopen(
            os.open(config.key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w"
        ) as key_file:
            key_file.write(secrets.token_hex(32))
    fingerprint = config.fingerprint()
    health = read_health(config)
    if health and health.get("fingerprint") == fingerprint:
        return
    if health:
        if not isinstance(health.get("pid"), int):
            sys.exit(
                f"agy-prime: port {config.port} is taken by another server; set AGY_PRIME_PORT"
            )
        os.kill(health["pid"], signal.SIGTERM)
        wait_for(
            lambda: read_health(config) is None,
            f"the outdated shim on port {config.port} did not stop",
        )
    with config.log_file.open("a") as log_file:
        subprocess.Popen(
            [
                sys.executable,
                "-I",
                __file__,
                "serve",
                "--port",
                str(config.port),
                "--state-dir",
                str(config.state_dir),
            ],
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    wait_for(
        lambda: (read_health(config) or {}).get("fingerprint") == fingerprint,
        f"the shim did not start, see {config.log_file}",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("ensure", "serve"))
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    args = parser.parse_args()
    config = Config.from_env(args.port, args.state_dir)
    if args.command == "ensure":
        ensure(config)
    else:
        serve(config)


if __name__ == "__main__":
    main()
