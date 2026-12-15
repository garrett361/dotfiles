import pytest
from conftest import World


@pytest.mark.parametrize(
    ("selection", "expected"),
    [
        ("-1:", ["third"]),
        ("-3:", ["second", "third", "third"]),
        (":", ["first", "second", "third", "third"]),
        ("0", ["first"]),
        ("::2", ["first", "third"]),
    ],
)
def test_status_message_slice(world: World, selection: str, expected: list[str]) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@say first\n@say second\n@say third")
    world.settled(task_id)
    result = orchestrator.dg("status", task_id, f"--messages={selection}")
    assert result.code == 0, result
    assert result.json["messages"] == expected
    assert result.json["task"]["result"] == "third"
    text = orchestrator.dg("status", task_id, f"--messages={selection}", json_output=False)
    for message in expected:
        assert message in text.stdout
    follow = orchestrator.dg("send", task_id, input="@say fourth").json["task_id"]
    world.settled(follow)
    assert orchestrator.dg("status", follow, "--messages=:").json["messages"] == [
        "fourth",
        "fourth",
    ]


def test_status_rejects_invalid_slice(world: World) -> None:
    orchestrator = world.orchestrator()
    task_id = orchestrator.delegate("@say done")
    result = orchestrator.dg("status", task_id, "--messages=::0")
    assert result.json["error"]["kind"] == "bad_arguments"
