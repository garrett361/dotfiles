"""Install bundled skills and role-requested hooks after preflighting every destination."""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path
from typing import TYPE_CHECKING

from delegate.store import storage_errors, write_atomic

if TYPE_CHECKING:
    from delegate.harnesses.base import Harnesses, SetupHook
    from delegate.types import Refusal

RECEIPT = ".delegate-install.json"


def settings_update(path: Path, hooks: tuple[SetupHook, ...]) -> str:
    data = json.loads(path.read_text()) if path.exists() else {}
    if not isinstance(data, dict) or not isinstance(data.get("hooks", {}), dict):
        raise ValueError(str(path))
    events = data.setdefault("hooks", {})
    for hook in hooks:
        groups = events.setdefault(hook.event, [])
        if not isinstance(groups, list) or any(
            not isinstance(group, dict) or not isinstance(group.get("hooks"), list)
            for group in groups
        ):
            raise ValueError(str(path))
        command = {"type": "command", "command": shlex.join(hook.argv)}
        if not any(
            group.get("matcher") == hook.matcher and command in group["hooks"] for group in groups
        ):
            groups.append({"matcher": hook.matcher, "hooks": [command]})
    return json.dumps(data, indent=2) + "\n"


def install(
    harnesses: Harnesses,
    *,
    home: Path,
    destination: Path | None,
    settings: Path | None,
    write: bool,
    errors: list[Refusal],
) -> tuple[dict[str, object], ...]:
    source = Path(__file__).resolve().parents[1] / "skills" / "delegate"
    if not source.is_dir():
        source = Path(__file__).parent / "skills" / "delegate"
    if not (source / "SKILL.md").is_file():
        raise ValueError(str(source))
    folders = (
        (destination.expanduser().absolute(),)
        if destination is not None
        else tuple(
            dict.fromkeys(
                home / folder
                for harness in harnesses.values()
                for folder in harness.orchestrator.skill_directories
            )
        )
    )
    requests: dict[Path, tuple[SetupHook, ...]] = {}
    for harness in harnesses.values():
        for hook in harness.orchestrator.setup_hooks:
            path = (
                settings.expanduser() if settings is not None else home / hook.settings
            ).resolve()
            requests[path] = (*requests.get(path, ()), hook)
    if write:
        updates = {path: settings_update(path, hooks) for path, hooks in requests.items()}
        for folder in folders:
            link = folder / source.name
            receipt = folder / RECEIPT
            record = json.loads(receipt.read_text()) if receipt.exists() else None
            if receipt.is_symlink() or (
                receipt.exists()
                and (not isinstance(record, dict) or not isinstance(record.get("target"), str))
            ):
                raise ValueError(str(receipt))
            if os.path.lexists(link) and not (
                link.is_symlink()
                and record is not None
                and str(link.readlink()) == record["target"]
            ):
                raise ValueError(str(link))
    action = "installed" if write else "preview"
    records: list[dict[str, object]] = []
    for folder in folders:
        link = folder / source.name
        with storage_errors(str(link), errors):
            if write:
                folder.mkdir(parents=True, exist_ok=True)
                if link.is_symlink() and link.readlink() != source:
                    link.unlink()
                write_atomic(folder / RECEIPT, json.dumps({"target": str(source)}))
                if not link.is_symlink():
                    link.symlink_to(source, target_is_directory=True)
            records.append(
                {"kind": "link", "action": action, "path": str(link), "source": str(source)}
            )
    for path in requests:
        with storage_errors(str(path), errors):
            if write and (not path.exists() or path.read_text() != updates[path]):
                mode = path.stat().st_mode & 0o777 if path.exists() else 0o600
                path.parent.mkdir(parents=True, exist_ok=True)
                write_atomic(path, updates[path])
                path.chmod(mode)
            records.append(
                {"kind": "settings", "action": action, "path": str(path), "source": None}
            )
    return tuple(records)
