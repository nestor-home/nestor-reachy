"""The assistant moves the robot through its tools, in the conversations that go through it."""

import asyncio
from pathlib import Path

import pytest
from nestor_satellite import TOOLS, Risk

from nestor_reachy import ReachySatellite, SafeRobot
from nestor_reachy.tools import body_tools

from .doubles import Clock, Frames, RecordingRobot, on_the_clock


def test_with_a_body_it_offers_its_moves_to_the_assistant_and_says_what_it_is(tmp_path: Path) -> None:
    reachy = ReachySatellite("http://h:8471", "salon", robot=SafeRobot(RecordingRobot()), tokens=tmp_path / "t.json",
                             environ={})  # fmt: skip
    manifest = reachy.satellite.manifest
    assert TOOLS in manifest.names
    assert [(t.name, t.risk) for t in manifest.tools] == [("emote", Risk.WRITE)]
    (emote,) = manifest.tools
    assert "small desk robot" in emote.description, "the model knows it is a robot here"
    assert {"yes", "no", "joy", "ahem"} <= set(emote.parameters["properties"]["emotion"]["enum"])

    bodiless = ReachySatellite("http://h:8471", "salon", robot=None, tokens=tmp_path / "u.json", environ={})
    assert TOOLS not in bodiless.satellite.manifest.names and not bodiless.satellite.manifest.tools


@pytest.mark.parametrize(("emotion", "axis"), [("yes", "pitch"), ("no", "yaw"), ("joy", "roll")])
async def test_emote_moves_the_head_and_answers_once_it_is_done(emotion: str, axis: str) -> None:
    clock = Clock()
    motors, animator = on_the_clock(clock)
    tool = body_tools(animator).get("emote")
    assert tool is not None
    with Frames(clock, heard=animator) as frames:
        await animator.start()
        try:
            await frames.until(lambda: bool(motors.targets))
            sent = len(motors.targets)
            answering = asyncio.ensure_future(tool.handler({"emotion": emotion}))
            frames.heard = None
            await frames.until(answering.done)
            answer = answering.result()
            moved = motors.targets[sent:]
        finally:
            await animator.close()
    assert answer.startswith("The robot ")
    along = [getattr(p, axis) for p in moved]
    assert max(along) - min(along) > 5, f"the head moved in {axis}"
