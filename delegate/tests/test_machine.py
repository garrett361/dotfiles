from dataclasses import replace
from typing import get_args

import pytest

from delegate.machine import lost, new_task
from delegate.model import TERMINAL, Status, Task
from delegate.types import Question, RequestId, TaskId, ThreadId

OPEN_QUESTION = Question(request_id=RequestId("r1"), text="which branch?", choices=())


def started() -> Task:
    return new_task(
        task_id=TaskId("a41c"), thread_id=ThreadId("b7e2"), title="t", role="review", created=1.0
    )


def test_new_task_starts_undelivered_with_no_result() -> None:
    task = started()
    assert (task.status, task.delivery, task.result, task.failure) == (
        "starting",
        "pending",
        None,
        None,
    )


@pytest.mark.parametrize("status", get_args(Status))
def test_lost_fails_only_an_unsettled_task(status: Status) -> None:
    pending = (OPEN_QUESTION,) if status == "waiting" else ()
    task = replace(started(), status=status, pending=pending)
    marked = lost(task)
    if status in TERMINAL:
        assert marked == task
    else:
        assert (marked.status, marked.failure, marked.pending) == (
            "failed",
            "supervisor_lost",
            (),
        )
