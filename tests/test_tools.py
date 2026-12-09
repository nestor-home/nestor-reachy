"""The assistant moves the robot through its tools, in the conversations that go through it."""

import asyncio
from pathlib import Path

import pytest
from nestor_satellite import TOOLS, Risk

from nestor_reachy import Animator, ReachySatellite, SafeRobot
from nestor_reachy.tools import body_tools

from .doubles import RecordingRobot, heartbeat, until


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
    motors = RecordingRobot()
    animator = Animator(SafeRobot(motors))
    animator.connected(True)
    tool = body_tools(animator).get(name)
    assert tool is not None
    beating = asyncio.create_task(heartbeat(animator))
    await animator.start()
    try:
        await until(lambda: bool(motors.targets))
        sent = len(motors.targets)
        answer = await tool.handler(arguments)
        moved = motors.targets[sent:]
    finally:
        beating.cancel()
        await animator.close()
    assert answer.startswith("The robot ")
    assert len({(round(p.roll), round(p.pitch), round(p.yaw)) for p in moved}) > 3, "the head moved"
