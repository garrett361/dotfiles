"""step(): the thread state machine, pure, with no I/O."""

from dataclasses import replace

from delegate.model import TERMINAL, Role, Task
from delegate.types import TaskId, ThreadId


def new_task(
    *, task_id: TaskId, thread_id: ThreadId, title: str, role: Role, created: float
) -> Task:
    """A task as delegated, before its supervisor reports ready."""
    return Task(
        id=task_id, thread_id=thread_id, title=title, role=role, status="starting", created=created
    )


def lost(task: Task) -> Task:
    """The task failed as supervisor_lost; a settled task stays as it is."""
    if task.status in TERMINAL:
        return task
    return replace(task, status="failed", failure="supervisor_lost", pending=())
