"""A recording robot, a manual clock, a microphone that hears a tone, and an animator linked to the core."""

import asyncio
import math
import struct
from collections.abc import Callable
from typing import Any

from nestor_satellite import Behavior, SilenceSource

from nestor_reachy import REST, Animator, Pose, Robot, SafeRobot
from nestor_reachy.pose import RATE_HZ, SLEEP


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class RecordingRobot(Robot):
    """The motors as calls: every target, and every motion or torque change in `events`, in order; the head is
    `at` the last pose it was sent to (at rest to begin with). A motion named in `waits` waits for its event before
    it is done; one named in `breaks` raises; with a `clock`, a motion takes its duration."""

    def __init__(self, *, clock: Clock | None = None) -> None:
        self.breaks: set[str] = set()
        self.waits: dict[str, asyncio.Event] = {}
        self.clock = clock
        self.targets: list[Pose] = []
        self.events: list[tuple[Any, ...]] = []
        self.closed = False
        self.at = REST

    async def present(self) -> Pose:
        await self._call("present")
        return self.at

    async def set_target(self, pose: Pose) -> None:
        await self._call("set")
        self.targets.append(pose)
        self.at = pose

    async def goto(self, pose: Pose, duration_s: float) -> None:
        self.events.append(("goto", pose, duration_s))
        await self._call("goto", duration_s)
        self.at = pose

    async def lie_down(self, duration_s: float) -> None:
        self.events.append(("lie down", duration_s))
        await self._call("lie down", duration_s)
        self.at = SLEEP

    async def torque(self, on: bool) -> None:
        self.events.append(("torque", on))
        await self._call("torque")

    async def close(self) -> None:
        self.closed = True

    async def _call(self, name: str, duration_s: float = 0.0) -> None:
        if name in self.breaks:
            raise ConnectionError("the daemon is gone")
        if name in self.waits:
            await self.waits[name].wait()
        if self.clock is not None:
            self.clock.now += duration_s


async def until(condition: Callable[[], bool], *, each: Callable[[], None] = lambda: None) -> None:
    """Wait for `condition`, calling `each` between two looks (to move a clock on); fail after 5 s."""
    async with asyncio.timeout(5):
        while not condition():
            each()
            await asyncio.sleep(0.005)


async def heartbeat(animator: Animator) -> None:
    """A core that keeps speaking: the watchdog never rests the robot."""
    while True:
        animator.heartbeat()
        await asyncio.sleep(0.1)


def on_the_clock(clock: Clock) -> tuple[RecordingRobot, Animator]:
    """A recording robot whose motions take their time on `clock`, and its animator, linked to the core."""
    motors = RecordingRobot(clock=clock)
    animator = Animator(SafeRobot(motors, clock=clock), clock=clock)
    animator.connected(True)
    return motors, animator


def frames(clock: Clock, *, heard: Animator | None = None) -> Callable[[], None]:
    """Each call moves `clock` on by a frame; with `heard`, a core that keeps speaking to it meanwhile."""

    def frame() -> None:
        clock.now += 1 / RATE_HZ
        if heard is not None:
            heard.heartbeat()

    return frame


def reach(poses: list[Pose]) -> float:
    """How far the head turned or tilted over these poses, in degrees."""
    return max(
        max(p.pitch for p in poses) - min(p.pitch for p in poses), max(p.yaw for p in poses) - min(p.yaw for p in poses)
    )


def laid_down(events: list[tuple[Any, ...]]) -> bool:
    """The last calls of a soft stop: the head lies down, then the motors go off."""
    return [event[0] for event in events[-2:]] == ["lie down", "torque"] and events[-1] == ("torque", False)


class ToneSource(SilenceSource):
    """A microphone that hears a steady tone, in real time: once woken, sound goes out."""

    async def read(self) -> bytes:
        frame = await super().read()
        samples = len(frame) // 2
        return struct.pack(
            f"<{samples}h", *(int(3000 * math.sin(2 * math.pi * 440 * i / 48000)) for i in range(samples))
        )


def linked(clock: Clock, behavior: Behavior = Behavior.IDLE) -> Animator:
    """An animator over a recording robot, linked to a core that just spoke, showing `behavior`."""
    animator = Animator(SafeRobot(RecordingRobot()), clock=clock)
    animator.connected(True)
    animator.behavior(behavior)
    return animator
