import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from delegate.control import CloseRequest, call


def test_previous_supervisor_refuses_with_upgrade_guidance() -> None:
    async def scenario() -> None:
        async def previous(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            await reader.readline()
            writer.write(b'{"task":null}\n')
            await writer.drain()
            writer.close()

        with TemporaryDirectory(dir="/tmp") as folder:
            path = Path(folder) / "control.sock"
            server = await asyncio.start_unix_server(previous, path=str(path))
            async with server:
                result = await call(path, CloseRequest())
        assert result.refusal is not None
        assert result.refusal.kind == "control_version"

    asyncio.run(scenario())


def test_staged_control_requires_an_addressed_task() -> None:
    import pytest
    from pydantic import TypeAdapter, ValidationError

    from delegate.control import V4Request, V4Response, request_adapter, response_adapter

    requests = TypeAdapter(V4Request)
    for body in ({"op": "send", "delivery": "queue", "text": "next"}, {"op": "cancel"}):
        with pytest.raises(ValidationError):
            requests.validate_python(body)
        assert requests.validate_python(dict(body, task_id="a")).task_id == "a"
    receipt = {"sent": {"task_id": "b", "delivery": "queue", "outcome": "started"}}
    responses = TypeAdapter(V4Response)
    assert responses.dump_python(responses.validate_python(receipt), exclude_none=True) == receipt
    assert request_adapter().validate_python({"op": "cancel"}).task_id is None
    assert (
        response_adapter()
        .validate_python({"sent": {"task_id": "a", "delivery": "restarted"}})
        .sent.delivery
        == "restarted"
    )
