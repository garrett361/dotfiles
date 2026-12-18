"""The per-thread control socket and its client: one JSON line each way per connection."""

import asyncio
import contextlib
import hashlib
import json
import os
import socket
import stat
import struct
import sys
from collections.abc import AsyncGenerator, Callable, Coroutine, Mapping
from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from delegate.machine import Sent
from delegate.model import Task, Thread
from delegate.store import Store
from delegate.types import Refusal, RequestId, SendDelivery, TaskId, ThreadId

if TYPE_CHECKING:
    from pydantic import TypeAdapter

RUNTIME_ENV = "DG_RUNTIME_DIR"
RUNTIME_ROOT = Path("/tmp")
LONGEST_THREAD_ID = ThreadId("0" * 16)
FORBID = {"extra": "forbid", "cache_strings": False}
CONTROL_VERSION = 8
BUILD_SUFFIXES = frozenset({".py", ".json", ".md"})
LINE_LIMIT = 16 * 1024 * 1024
SOL_LOCAL = 0
LOCAL_PEERCRED = 1
LOCAL_PEERPID = 2
XUCRED_SIZE = 76
UCRED = struct.Struct("3i")


@dataclass(frozen=True, kw_only=True, slots=True)
class ReplyRequest:
    __pydantic_config__ = FORBID

    op: Literal["reply"] = "reply"
    task_id: TaskId
    request_id: RequestId
    text: str | None = None
    choice: str | None = None
    verdict: Literal["allow_once", "allow_session", "deny"] | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class WaitRequest:
    __pydantic_config__ = FORBID

    op: Literal["wait"] = "wait"
    task_id: TaskId
    caller: str | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class WatchRequest:
    __pydantic_config__ = FORBID

    op: Literal["watch"] = "watch"
    task_id: TaskId


@dataclass(frozen=True, kw_only=True, slots=True)
class NoteRequest:
    __pydantic_config__ = FORBID

    op: Literal["note"] = "note"
    text: str
    expires_at: float


@dataclass(frozen=True, kw_only=True, slots=True)
class CloseRequest:
    __pydantic_config__ = FORBID

    op: Literal["close"] = "close"


@dataclass(frozen=True, kw_only=True, slots=True)
class ReownRequest:
    __pydantic_config__ = FORBID

    op: Literal["reown"] = "reown"
    thread: Thread


@dataclass(frozen=True, kw_only=True, slots=True)
class SendRequest:
    __pydantic_config__ = FORBID

    op: Literal["send"] = "send"
    task_id: TaskId
    delivery: SendDelivery
    text: str
    schema: Mapping[str, object] | None = None
    receipt: tuple[str, str] | None = None


def replay_send(
    store: Store, thread_id: ThreadId, receipt: tuple[str, str]
) -> Sent | Refusal | None:
    key, digest = receipt
    for event in reversed(store.thread_events(thread_id)):
        recorded = event.get("receipt")
        if event.get("type") in ("Send", "SendReserved") and recorded and recorded[0] == key:
            if recorded[1] != digest:
                return Refusal(kind="request_conflict", fields={"request_id": key})
            outcome = event["delivery"]
            task_id = event["task_id"]
            if outcome == "steer" or not store.exists(task_id):
                return Refusal(kind="queue_unknown", fields={"task_id": task_id})
            delivery = "steer" if outcome in ("steered", "prompt") else "queue"
            return Sent(task_id=task_id, delivery=delivery, outcome=outcome)
    return None


@dataclass(frozen=True, kw_only=True, slots=True)
class CancelRequest:
    __pydantic_config__ = FORBID

    op: Literal["cancel"] = "cancel"
    task_id: TaskId


Request = (
    SendRequest
    | ReplyRequest
    | CancelRequest
    | WaitRequest
    | CloseRequest
    | ReownRequest
    | WatchRequest
    | NoteRequest
)


@dataclass(frozen=True, kw_only=True, slots=True)
class Response:
    __pydantic_config__ = FORBID

    sent: Sent | None = None
    task: Task | None = None
    refusal: Refusal | None = None


Handler = Callable[[Request, int | None], Coroutine[Any, Any, Response]]


class Unreachable(ConnectionError):
    """No supervisor answers on the thread's socket."""


@cache
def request_adapter() -> "TypeAdapter[Request]":
    from pydantic import TypeAdapter

    return TypeAdapter(Request, config={"cache_strings": False})


@cache
def response_adapter() -> "TypeAdapter[Response]":
    from pydantic import TypeAdapter

    return TypeAdapter(Response)


def runtime_dir(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    return Path(env.get(RUNTIME_ENV) or RUNTIME_ROOT / f"dg-{os.getuid()}")


def socket_path(
    state_root: Path, thread_id: ThreadId, environ: Mapping[str, str] | None = None
) -> Path:
    """A short path on local disk, unique per state folder and thread."""
    digest = hashlib.sha256(str(state_root.resolve()).encode()).hexdigest()[:8]
    return runtime_dir(environ) / f"{digest}-{thread_id}.sock"


def private_socket(
    state_root: Path, thread_id: ThreadId, environ: Mapping[str, str] | None = None
) -> Path:
    path = socket_path(state_root, thread_id, environ).absolute()
    return path.with_name(f"{path.stem}-pa.sock")


def socket_limit() -> int:
    return 104 if sys.platform == "darwin" else 108


def runtime_refusal(state_root: Path, environ: Mapping[str, str] | None = None) -> Refusal | None:
    """A refusal when the longest socket path under the runtime folder cannot bind."""
    path = private_socket(state_root, LONGEST_THREAD_ID, environ)
    length = len(os.fsencode(path))
    limit = socket_limit()
    if length < limit:
        return None
    fields = {
        "length": str(length),
        "limit": str(limit),
        "runtime_dir": str(runtime_dir(environ)),
        "folder": str(RUNTIME_ROOT / f"dg-{os.getuid()}"),
    }
    return Refusal(kind="runtime_path", fields=fields)


def prepare(path: Path) -> None:
    """Make the socket's folder owner-only and ours, refusing a symlink or another user's."""
    folder = path.parent
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = folder.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
        raise PermissionError(folder)
    folder.chmod(0o700)
    path.unlink(missing_ok=True)


def remove(path: Path) -> None:
    path.unlink(missing_ok=True)


def peer(sock: socket.socket) -> tuple[int | None, int | None]:
    """The connecting process's pid and uid, where the platform tells them."""
    if sys.platform == "linux":
        pid, uid, _ = UCRED.unpack(
            sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, UCRED.size)
        )
        return pid, uid
    if sys.platform == "darwin":
        pid = struct.unpack("i", sock.getsockopt(SOL_LOCAL, LOCAL_PEERPID, 4))[0]
        _, uid = struct.unpack_from("Ii", sock.getsockopt(SOL_LOCAL, LOCAL_PEERCRED, XUCRED_SIZE))
        return pid, uid
    return None, None


def encode(record: Request | Response) -> bytes:
    if isinstance(record, Response):
        data = response_adapter().dump_json(record, exclude_none=True)
    else:
        data = request_adapter().dump_json(record)
    prefix = f'{{"protocol_version":{CONTROL_VERSION}'.encode()
    return prefix + (b"," + data[1:] if data != b"{}" else b"}") + b"\n"


async def connection(
    handle: Handler, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    from pydantic import ValidationError

    try:
        pid, uid = peer(writer.get_extra_info("socket"))
        if uid is not None and uid != os.getuid():
            return
        try:
            raw = json.loads(await reader.readline())
            if raw.pop("protocol_version", None) != CONTROL_VERSION:
                writer.write(encode(version_refusal()))
                await writer.drain()
                return
            request = request_adapter().validate_python(raw)
        except (ValidationError, ValueError, AttributeError):
            return
        async with asyncio.TaskGroup() as group:
            answer = group.create_task(handle(request, pid))
            hangup = group.create_task(reader.read(1))
            await asyncio.wait({answer, hangup}, return_when=asyncio.FIRST_COMPLETED)
            if not answer.done():
                answer.cancel()
                return
            hangup.cancel()
            writer.write(encode(answer.result()))
            await writer.drain()
    except (ConnectionError, asyncio.IncompleteReadError):
        return
    finally:
        writer.close()


@contextlib.asynccontextmanager
async def serve(path: Path, handle: Handler) -> AsyncGenerator[None]:
    """Answer requests on path until the block exits; each answer comes from handle."""
    prepare(path)
    server = await asyncio.start_unix_server(
        partial(connection, handle), path=str(path), limit=LINE_LIMIT
    )
    try:
        yield
    finally:
        server.close()
        remove(path)


async def call(path: Path, request: Request, timeout_s: float | None = None) -> Response:
    """Send one request and read its answer; Unreachable when no supervisor listens."""
    try:
        reader, writer = await asyncio.open_unix_connection(str(path), limit=LINE_LIMIT)
    except (FileNotFoundError, ConnectionRefusedError) as error:
        raise Unreachable(path) from error
    try:
        _, uid = peer(writer.get_extra_info("socket"))
        if uid is not None and uid != os.getuid():
            raise Unreachable(path)
        writer.write(encode(request))
        await writer.drain()
        line = await asyncio.wait_for(reader.readline(), timeout_s)
    except TimeoutError:
        raise
    except OSError as error:
        raise Unreachable(path) from error
    finally:
        writer.close()
    if not line:
        if isinstance(request, CloseRequest):
            raise Unreachable(path)
        return version_refusal()
    raw = json.loads(line)
    if raw.pop("protocol_version", None) != CONTROL_VERSION:
        return version_refusal()
    return response_adapter().validate_python(raw)


def version_refusal() -> Response:
    return Response(refusal=Refusal(kind="control_version", fields={}))


def build_id(root: Path | None = None) -> str:
    """A short digest of the installed package's source and template files."""
    package = Path(__file__).parent if root is None else root
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*")):
        if path.is_file() and path.suffix in BUILD_SUFFIXES and "__pycache__" not in path.parts:
            digest.update(path.relative_to(package).as_posix().encode() + b"\0")
            digest.update(path.read_bytes())
    return digest.hexdigest()[:12]
