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
