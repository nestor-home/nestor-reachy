"""The assistant moves the robot through its tools, in the conversations that go through it."""

import asyncio
from pathlib import Path

import pytest
from nestor_satellite import TOOLS, Risk

from nestor_reachy import ReachySatellite, SafeRobot
from nestor_reachy.tools import body_tools

from .doubles import Clock, RecordingRobot, frames, on_the_clock, reach, until


def test_with_a_body_it_offers_its_moves_to_the_assistant_and_says_what_it_is(tmp_path: Path) -> None:
    reachy = ReachySatellite("http://h:8471", "salon", robot=SafeRobot(RecordingRobot()), tokens=tmp_path / "t.json",
                             environ={})  # fmt: skip
    manifest = reachy.satellite.manifest
    assert TOOLS in manifest.names
    assert {(t.name, t.risk) for t in manifest.tools} == {
        (name, Risk.WRITE) for name in ("nod", "shake_head", "emote", "look_toward")
    }
    assert all("small desk robot" in t.description for t in manifest.tools), "the model knows it is a robot here"

    bodiless = ReachySatellite("http://h:8471", "salon", robot=None, tokens=tmp_path / "u.json", environ={})
    assert TOOLS not in bodiless.satellite.manifest.names and not bodiless.satellite.manifest.tools


@pytest.mark.parametrize(
    ("name", "arguments"),
    [("nod", {}), ("shake_head", {}), ("emote", {"emotion": "joy"}), ("look_toward", {"direction": "left"})],
)
async def test_each_tool_moves_the_head_and_answers_once_it_is_done(name: str, arguments: dict[str, str]) -> None:
    clock = Clock()
    motors, animator = on_the_clock(clock)
    tool = body_tools(animator).get(name)
    assert tool is not None
    await animator.start()
    try:
        await until(lambda: bool(motors.targets), each=frames(clock, heard=animator))
        sent = len(motors.targets)
        answering = asyncio.ensure_future(tool.handler(arguments))
        await until(answering.done, each=frames(clock))
        answer = answering.result()
        moved = motors.targets[sent:]
    finally:
        await animator.close()
    assert answer.startswith("The robot ")
    assert reach(moved) > 5, "the head moved"
