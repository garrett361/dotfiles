"""Codex app-server wire types, the part of its schema dg uses, and the drift check."""

import json
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from functools import cache
from pathlib import Path
from types import NoneType, UnionType
from typing import TYPE_CHECKING, Any, Literal, TypeVar, Union, get_args, get_origin, get_type_hints

if TYPE_CHECKING:
    from pydantic import TypeAdapter

STORED = Path(__file__).with_name("codex_protocol.json")
BUNDLE = "codex_app_server_protocol.schemas.json"
GENERATE = ("app-server", "generate-json-schema", "--experimental", "--out")
GENERATE_TIMEOUT_S = 60.0
ABSENT = "absent"
ANY = "any"
NULL = "null"
PARAMS = "Params"
RESPONSE = "Response"
THREAD_ITEM = "#/definitions/v2/ThreadItem"
UNREADABLE = "generate-json-schema"

T = TypeVar("T")
RpcId = int | str
TurnStatus = Literal["completed", "interrupted", "failed", "inProgress"]
ApprovalPolicy = Literal["untrusted", "on-request", "never"]
Reviewer = Literal["user", "auto_review"]
SandboxKind = Literal["readOnly", "workspaceWrite", "dangerFullAccess"]
ModeKind = Literal["default", "plan"]
Decision = Literal["accept", "acceptForSession", "decline"]
MessageKind = Literal["ClientRequest", "ServerRequest", "ServerNotification"]


@dataclass(frozen=True, kw_only=True, slots=True)
class ClientInfo:
    name: str
    version: str


@dataclass(frozen=True, kw_only=True, slots=True)
class Capabilities:
    experimentalApi: bool
    optOutNotificationMethods: tuple[str, ...]


@dataclass(frozen=True, kw_only=True, slots=True)
class InitializeParams:
    clientInfo: ClientInfo
    capabilities: Capabilities


@dataclass(frozen=True, kw_only=True, slots=True)
class InitializeResult:
    userAgent: str


@dataclass(frozen=True, kw_only=True, slots=True)
class AccountParams:
    refreshToken: bool = False


@dataclass(frozen=True, kw_only=True, slots=True)
class Account:
    type: str


@dataclass(frozen=True, kw_only=True, slots=True)
class AccountResult:
    requiresOpenaiAuth: bool
    account: Account | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class ThreadStartParams:
    cwd: str
    model: str
    config: Mapping[str, object]


@dataclass(frozen=True, kw_only=True, slots=True)
class ThreadResumeParams:
    threadId: str
    cwd: str
    model: str
    config: Mapping[str, object]
    excludeTurns: bool


@dataclass(frozen=True, kw_only=True, slots=True)
class ThreadRef:
    id: str


@dataclass(frozen=True, kw_only=True, slots=True)
class ThreadResult:
    thread: ThreadRef
    model: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class TextInput:
    type: Literal["text"] = "text"
    text: str


@dataclass(frozen=True, kw_only=True, slots=True)
class SandboxPolicy:
    type: SandboxKind
    writableRoots: tuple[str, ...] | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class CollaborationSettings:
    model: str
    reasoning_effort: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class CollaborationMode:
    mode: ModeKind
    settings: CollaborationSettings


@dataclass(frozen=True, kw_only=True, slots=True)
class TurnStartParams:
    threadId: str
    input: tuple[TextInput, ...]
    approvalPolicy: ApprovalPolicy
    approvalsReviewer: Reviewer
    sandboxPolicy: SandboxPolicy
    collaborationMode: CollaborationMode
    effort: str | None = None
    outputSchema: Mapping[str, object] | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class TurnError:
    message: str
    codexErrorInfo: object = None


@dataclass(frozen=True, kw_only=True, slots=True)
class Turn:
    id: str
    status: TurnStatus
    error: TurnError | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class TurnResult:
    turn: Turn


@dataclass(frozen=True, kw_only=True, slots=True)
class TurnSteerParams:
    threadId: str
    expectedTurnId: str
    input: tuple[TextInput, ...]


@dataclass(frozen=True, kw_only=True, slots=True)
class SteerResult:
    turnId: str


@dataclass(frozen=True, kw_only=True, slots=True)
class ThreadCleanParams:
    threadId: str


@dataclass(frozen=True, kw_only=True, slots=True)
class TurnInterruptParams:
    threadId: str
    turnId: str


@dataclass(frozen=True, kw_only=True, slots=True)
class TurnNotification:
    threadId: str
    turn: Turn


@dataclass(frozen=True, kw_only=True, slots=True)
class ItemNotification:
    threadId: str
    turnId: str
    item: Mapping[str, object]


@dataclass(frozen=True, kw_only=True, slots=True)
class TokenBreakdown:
    inputTokens: int
    cachedInputTokens: int
    outputTokens: int
    reasoningOutputTokens: int | None = None
    cacheWriteInputTokens: int = 0


@dataclass(frozen=True, kw_only=True, slots=True)
class TokenUsage:
    total: TokenBreakdown
    last: TokenBreakdown


@dataclass(frozen=True, kw_only=True, slots=True)
class TokenUsageNotification:
    threadId: str
    turnId: str
    tokenUsage: TokenUsage


@dataclass(frozen=True, kw_only=True, slots=True)
class ErrorNotification:
    threadId: str
    turnId: str
    willRetry: bool
    error: TurnError


@dataclass(frozen=True, kw_only=True, slots=True)
class RateLimitWindow:
    usedPercent: int
    windowDurationMins: int | None = None
    resetsAt: int | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class RateLimits:
    limitId: str | None = None
    primary: RateLimitWindow | None = None
    secondary: RateLimitWindow | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class RateLimitsNotification:
    rateLimits: RateLimits


@dataclass(frozen=True, kw_only=True, slots=True)
class CommandApprovalParams:
    threadId: str
    turnId: str
    itemId: str
    command: str | None = None
    reason: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class FileApprovalParams:
    threadId: str
    turnId: str
    itemId: str
    reason: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class ApprovalResponse:
    decision: Decision


@dataclass(frozen=True, kw_only=True, slots=True)
class UserInputOption:
    label: str


@dataclass(frozen=True, kw_only=True, slots=True)
class UserInputQuestion:
    id: str
    question: str
    options: tuple[UserInputOption, ...] | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class UserInputParams:
    threadId: str
    turnId: str
    itemId: str
    questions: tuple[UserInputQuestion, ...]


@dataclass(frozen=True, kw_only=True, slots=True)
class UserInputAnswer:
    answers: tuple[str, ...]


@dataclass(frozen=True, kw_only=True, slots=True)
class UserInputResponse:
    answers: Mapping[str, UserInputAnswer]


@dataclass(frozen=True, kw_only=True, slots=True)
class AgentMessageItem:
    type: Literal["agentMessage"]
    id: str
    text: str


@dataclass(frozen=True, kw_only=True, slots=True)
class PlanItem:
    type: Literal["plan"]
    id: str
    text: str


@dataclass(frozen=True, kw_only=True, slots=True)
class CommandItem:
    type: Literal["commandExecution"]
    id: str
    command: str
    processId: str | None = None
    status: str = ""
    exitCode: int | None = None
    aggregatedOutput: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class FileUpdate:
    path: str


@dataclass(frozen=True, kw_only=True, slots=True)
class FileChangeItem:
    type: Literal["fileChange"]
    id: str
    changes: tuple[FileUpdate, ...]


@dataclass(frozen=True, kw_only=True, slots=True)
class McpToolItem:
    type: Literal["mcpToolCall"]
    id: str
    server: str
    tool: str


@dataclass(frozen=True, kw_only=True, slots=True)
class DynamicToolItem:
    type: Literal["dynamicToolCall"]
    id: str
    tool: str


@dataclass(frozen=True, kw_only=True, slots=True)
class WebSearchItem:
    type: Literal["webSearch"]
    id: str
    query: str


Item = (
    AgentMessageItem
    | PlanItem
    | CommandItem
    | FileChangeItem
    | McpToolItem
    | DynamicToolItem
    | WebSearchItem
)
ITEMS: Mapping[str, type[Item]] = {
    get_args(get_type_hints(cls)["type"])[0]: cls for cls in get_args(Item)
}


@dataclass(frozen=True, kw_only=True, slots=True)
class Method:
    """One method dg uses, where codex's schema lists it, and its params and result."""

    kind: MessageKind
    params: type
    result: type | None = None


METHODS: Mapping[str, Method] = {
    "initialize": Method(kind="ClientRequest", params=InitializeParams, result=InitializeResult),
    "account/read": Method(kind="ClientRequest", params=AccountParams, result=AccountResult),
    "thread/start": Method(kind="ClientRequest", params=ThreadStartParams, result=ThreadResult),
    "thread/resume": Method(kind="ClientRequest", params=ThreadResumeParams, result=ThreadResult),
    "turn/start": Method(kind="ClientRequest", params=TurnStartParams, result=TurnResult),
    "turn/steer": Method(kind="ClientRequest", params=TurnSteerParams, result=SteerResult),
    "thread/backgroundTerminals/clean": Method(kind="ClientRequest", params=ThreadCleanParams),
    "turn/interrupt": Method(kind="ClientRequest", params=TurnInterruptParams),
    "turn/started": Method(kind="ServerNotification", params=TurnNotification),
    "turn/completed": Method(kind="ServerNotification", params=TurnNotification),
    "item/started": Method(kind="ServerNotification", params=ItemNotification),
    "item/completed": Method(kind="ServerNotification", params=ItemNotification),
    "thread/tokenUsage/updated": Method(kind="ServerNotification", params=TokenUsageNotification),
    "error": Method(kind="ServerNotification", params=ErrorNotification),
    "account/rateLimits/updated": Method(kind="ServerNotification", params=RateLimitsNotification),
    "item/commandExecution/requestApproval": Method(
        kind="ServerRequest", params=CommandApprovalParams, result=ApprovalResponse
    ),
    "item/fileChange/requestApproval": Method(
        kind="ServerRequest", params=FileApprovalParams, result=ApprovalResponse
    ),
    "item/tool/requestUserInput": Method(
        kind="ServerRequest", params=UserInputParams, result=UserInputResponse
    ),
}


@cache
def adapter(cls: type) -> "TypeAdapter[Any]":
    from pydantic import TypeAdapter

    return TypeAdapter(cls)


def parse(cls: type[T], raw: object) -> T:
    """Validate a decoded frame part as cls; unknown fields are ignored, as in T3's decoders."""
    return adapter(cls).validate_python(raw)


def item(raw: Mapping[str, object]) -> Item | None:
    """A thread item dg reads, or None for any other kind."""
    cls = ITEMS.get(str(raw.get("type")))
    return None if cls is None else parse(cls, raw)


def encode(value: object) -> object:
    """A wire record as JSON data, leaving out its unset fields."""
    if is_dataclass(value) and not isinstance(value, type):
        return {
            spec.name: encode(found)
            for spec in fields(value)
            if (found := getattr(value, spec.name)) is not None
        }
    if isinstance(value, tuple):
        return [encode(part) for part in value]
    if isinstance(value, Mapping):
        return {key: encode(part) for key, part in value.items()}
    return value


def lookup(bundle: Mapping[str, Any], ref: str) -> Mapping[str, Any] | None:
    node: Any = bundle
    for part in ref.removeprefix("#/").split("/"):
        node = node.get(part) if isinstance(node, Mapping) else None
    return node if isinstance(node, Mapping) else None


def is_null(node: object) -> bool:
    return isinstance(node, Mapping) and node.get("type") == NULL


def resolve(node: object, bundle: Mapping[str, Any]) -> Mapping[str, Any]:
    """Follow references and drop the null half of an optional, until a concrete node."""
    while isinstance(node, Mapping):
        if "$ref" in node:
            node = lookup(bundle, node["$ref"])
            continue
        parts = node.get("allOf")
        if parts and len(parts) == 1:
            node = parts[0]
            continue
        options = node.get("anyOf") or node.get("oneOf")
        real = [option for option in options or () if not is_null(option)]
        if len(real) == 1:
            node = real[0]
            continue
        return node
    return {}


def without_none(tp: object) -> object:
    if get_origin(tp) not in (Union, UnionType):
        return tp
    real = [arg for arg in get_args(tp) if arg is not NoneType]
    if len(real) != 1:
        raise TypeError(tp)
    return real[0]


def enum_values(node: Mapping[str, Any], bundle: Mapping[str, Any]) -> set[str]:
    found = {str(value) for value in node.get("enum", ())}
    if "const" in node:
        found.add(str(node["const"]))
    for option in node.get("anyOf") or node.get("oneOf") or ():
        found |= enum_values(resolve(option, bundle), bundle)
    return found


def json_types(node: Mapping[str, Any], bundle: Mapping[str, Any]) -> list[str]:
    declared = node.get("type")
    found = {declared} if isinstance(declared, str) else set(declared or ())
    for option in node.get("anyOf") or node.get("oneOf") or ():
        found |= set(json_types(resolve(option, bundle), bundle))
    return sorted(found - {NULL}) or [ANY]


def tags(node: Mapping[str, Any], bundle: Mapping[str, Any]) -> set[str]:
    return enum_values(resolve(node.get("properties", {}).get("type", {}), bundle), bundle)


def kinds(cls: type) -> set[str]:
    """The values of a record's Literal type field, which pick its variants of a union."""
    hint = get_type_hints(cls).get("type")
    return {str(arg) for arg in get_args(hint)} if get_origin(hint) is Literal else set()


def shape(cls: type, node: Mapping[str, Any], bundle: Mapping[str, Any]) -> Mapping[str, Any]:
    """The object node a record reads: its tagged variants of a union, merged, or all of them."""
    options = [resolve(option, bundle) for option in node.get("oneOf") or node.get("anyOf") or ()]
    if not options:
        return node
    wanted = kinds(cls)
    if wanted:
        options = [option for option in options if wanted & tags(option, bundle)]
    if len(options) == 1:
        return options[0]
    names = {name for option in options for name in option.get("properties", {})}
    props = {
        name: {"anyOf": [o["properties"][name] for o in options if name in o.get("properties", {})]}
        for name in names
    }
    required = set.intersection(*(set(option.get("required", ())) for option in options or [{}]))
    return {"properties": props, "required": sorted(required)}


def project(
    tp: object, raw: object, bundle: Mapping[str, Any], *, outbound: bool = False
) -> object:
    """The part of a schema node that the wire type tp reads or writes."""
    node = resolve(raw, bundle)
    tp = without_none(tp)
    if isinstance(tp, type) and is_dataclass(tp):
        node = shape(tp, node, bundle)
        hints = get_type_hints(tp)
        names = [spec.name for spec in fields(tp)]
        props = node.get("properties", {})
        return {
            "fields": {
                name: project(hints[name], props[name], bundle, outbound=outbound)
                if name in props
                else ABSENT
                for name in names
            },
            "required": sorted(
                set(node.get("required", ()))
                if outbound
                else set(node.get("required", ())) & set(names)
            ),
        }
    origin = get_origin(tp)
    if origin is Literal:
        return {"enum": sorted(enum_values(node, bundle))}
    if origin is tuple:
        return {"items": project(get_args(tp)[0], node.get("items", {}), bundle, outbound=outbound)}
    if origin is Mapping:
        value = get_args(tp)[1]
        if value is object:
            return {"values": ANY}
        return {
            "values": project(
                value, node.get("additionalProperties", {}), bundle, outbound=outbound
            )
        }
    if tp is object:
        return ANY
    return {"type": json_types(node, bundle)}


def params_ref(bundle: Mapping[str, Any], kind: MessageKind, method: str) -> str | None:
    union = lookup(bundle, f"#/definitions/{kind}") or {}
    for option in union.get("oneOf", ()):
        props = option.get("properties", {})
        if method in props.get("method", {}).get("enum", ()):
            return props.get("params", {}).get("$ref")
    return None


def variant(bundle: Mapping[str, Any], kind: str) -> Mapping[str, Any] | None:
    union = resolve({"$ref": THREAD_ITEM}, bundle)
    for option in union.get("oneOf") or union.get("anyOf") or ():
        node = resolve(option, bundle)
        if kind in tags(node, bundle):
            return node
    return None


def surface(bundle: Mapping[str, Any]) -> dict[str, object]:
    """For each method and thread item dg uses, the schema it relies on."""
    found: dict[str, object] = {}
    for name, method in METHODS.items():
        ref = params_ref(bundle, method.kind, name)
        if ref is None:
            found[name] = ABSENT
            continue
        entry = {
            "params": project(
                method.params, {"$ref": ref}, bundle, outbound=method.kind == "ClientRequest"
            )
        }
        if method.result is not None:
            response = ref.removesuffix(PARAMS) + RESPONSE
            known = lookup(bundle, response) is not None
            entry["result"] = (
                project(
                    method.result,
                    {"$ref": response},
                    bundle,
                    outbound=method.kind == "ServerRequest",
                )
                if known
                else ABSENT
            )
        found[name] = entry
    for kind, cls in ITEMS.items():
        node = variant(bundle, kind)
        found[f"item/{kind}"] = ABSENT if node is None else project(cls, node, bundle)
    return found


def absent(value: object) -> bool:
    if value == ABSENT:
        return True
    if isinstance(value, Mapping):
        return any(absent(part) for part in value.values())
    return False


def generate(command: Sequence[str]) -> dict[str, Any]:
    """The schema bundle the codex at command generates."""
    with tempfile.TemporaryDirectory(prefix="dg-codex-") as folder:
        subprocess.run(
            [*command, *GENERATE, folder],
            capture_output=True,
            check=True,
            timeout=GENERATE_TIMEOUT_S,
        )
        return json.loads((Path(folder) / BUNDLE).read_text())


@cache
def stored() -> Mapping[str, Any]:
    return json.loads(STORED.read_text())


def stored_version() -> str:
    return str(stored()["codex_version"])


def changed(fresh: Mapping[str, object], saved: Mapping[str, object]) -> tuple[str, ...]:
    return tuple(
        sorted(name for name in fresh.keys() | saved.keys() if fresh.get(name) != saved.get(name))
    )


@cache
def drift(command: tuple[str, ...]) -> tuple[str, ...]:
    """The methods whose schema differs between the stored surface and the codex at command."""
    try:
        bundle = generate(command)
    except (OSError, subprocess.SubprocessError, ValueError):
        return (UNREADABLE,)
    return changed(surface(bundle), stored()["surface"])


def write(command: Sequence[str], version: str) -> dict[str, object]:
    """Store the surface of the codex at command, refusing one that lacks a part dg uses."""
    found = surface(generate(command))
    missing = sorted(name for name, value in found.items() if absent(value))
    if missing:
        raise ValueError(missing)
    STORED.write_text(json.dumps({"codex_version": version, "surface": found}, indent=1) + "\n")
    return found


def main(argv: list[str]) -> int:
    command = argv or ["codex"]
    run = subprocess.run([*command, "--version"], capture_output=True, text=True, check=True)
    write(command, run.stdout.split()[-1])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
