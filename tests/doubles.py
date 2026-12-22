"""A recording robot, a manual clock, a microphone that hears a tone, and an animator linked to the core."""

import asyncio
import math
import struct
from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any
from unittest.mock import patch

from nestor_satellite import Behavior, SilenceSource

import nestor_reachy.animator as animator_module
from nestor_reachy import REST, Animator, Pose, Robot, SafeRobot
from nestor_reachy.pose import RATE_HZ, SLEEP, Speeds, axes

ANTENNAS_ONLY = "antennas only"


def peak_speeds(poses: Iterable[Pose], dt: float) -> Speeds:
    """The fastest each kind of axis moved over `poses`, taken `dt` seconds apart."""
    angle = mm = antenna = 0.0  # axes: roll, pitch, yaw, z, the antennas, x, y
    previous: Pose | None = None
    for p in poses:
        if previous is not None:
            d = [abs(b - a) / dt for a, b in zip(axes(previous), axes(p), strict=True)]
            angle, mm, antenna = max(angle, *d[:3]), max(mm, d[3], *d[6:]), max(antenna, *d[4:6])
        previous = p
    return Speeds(angle, mm, antenna)


def within(speeds: Speeds, limit: Speeds) -> bool:
    eps = 1e-6
    return (speeds.angle_deg_s <= limit.angle_deg_s + eps and speeds.mm_s <= limit.mm_s + eps
            and speeds.antenna_rad_s <= limit.antenna_rad_s + eps)  # fmt: skip


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class RecordingRobot(Robot):
    """The motors as calls: every target, and every motion or torque change in `events`, in order (the antennas' alone
    marked so); the head is `at` the last pose it was sent to (at rest to begin with), a target of the antennas alone
    moving only them. A motion named in `waits` waits for its event before it is done; one named in `breaks` raises;
    with a `clock`, a motion takes its duration. The head reaches any pose but those `beyond` says it cannot."""

    def __init__(self, *, clock: Clock | None = None) -> None:
        self.beyond: Callable[[Pose], bool] = lambda _: False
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

    def reaches(self, pose: Pose) -> bool:
        return not self.beyond(pose)

    async def set_target(self, pose: Pose, *, head: bool = True) -> None:
        await self._call("set")
        self.at = pose if head else replace(self.at, antennas=pose.antennas)
        self.targets.append(self.at)

    async def goto(self, pose: Pose, duration_s: float) -> None:
        self.events.append(("goto", pose, duration_s))
        await self._call("goto", duration_s)
        self.at = pose

    async def lie_down(self, duration_s: float, *, head: bool = True) -> None:
        self.events.append(("lie down", duration_s) if head else ("lie down", duration_s, ANTENNAS_ONLY))
        await self._call("lie down", duration_s)
        self.at = SLEEP if head else replace(self.at, antennas=SLEEP.antennas)

    async def torque(self, on: bool, *, head: bool = True) -> None:
        self.events.append(("torque", on) if head else ("torque", on, ANTENNAS_ONLY))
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


class Frames:
    """The animation loop in step with the test: each of its frames waits for the test to grant it and moves `clock` a
    frame on, so no frame goes by unseen however late the loop or the test runs. With `heard`, a core that keeps
    speaking to the animator meanwhile. Out of the block, the loop runs on its own again."""

    def __init__(self, clock: Clock, *, heard: Animator | None = None) -> None:
        self.clock, self.heard, self.turns = clock, heard, 0
        self._permit = asyncio.Semaphore(0)
        self._granted = self._free = False

    def __enter__(self) -> "Frames":
        frames = self

        class Stepped:  # the animator's `asyncio`, the sleep between two frames of its loop granted by the test
            def __getattr__(self, name: str) -> Any:
                return getattr(asyncio, name)

            async def sleep(self, delay: float) -> None:
                task = asyncio.current_task()
                if frames._free or task is None or task.get_name() != "reachy animation":
                    await asyncio.sleep(delay)
                    return
                frames.turns += 1
                await frames._permit.acquire()
                frames._granted = False
                if not frames._free:
                    frames.clock.now += 1 / RATE_HZ
                    if frames.heard is not None:
                        frames.heard.heartbeat()

        self._patch = patch.object(animator_module, "asyncio", Stepped())
        self._patch.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._patch.stop()
        self._free = True
        self._permit.release()

    async def until(self, condition: Callable[[], bool]) -> None:
        """Frame after frame until `condition`; fail after 5 s."""
        async with asyncio.timeout(5):
            while not condition():
                turns = self.turns
                self._grant()
                while self.turns == turns and not condition():
                    await asyncio.sleep(0)

    async def run(self, count: int) -> None:
        """`count` frames."""
        end = self.turns + count
        await self.until(lambda: self.turns >= end)

    def _grant(self) -> None:
        if not self._granted:
            self._granted = True
            self._permit.release()


def reach(poses: list[Pose]) -> float:
    """How far the head turned, tilted or leaned over these poses, in degrees."""
    return max(max(map(axis, poses)) - min(map(axis, poses))
               for axis in (lambda p: p.roll, lambda p: p.pitch, lambda p: p.yaw))  # fmt: skip


def spread(pose: Pose) -> float:
    """How far the antennas are raised: the left one up, the right one up, added."""
    return pose.antennas[1] - pose.antennas[0]


def run_for(animator: Animator, clock: Clock, seconds: float) -> list[Pose]:
    """The targets of `seconds` of frames, a core speaking to it all along."""
    poses = []
    for _ in range(round(seconds * RATE_HZ)):
        clock.now += 1 / RATE_HZ
        animator.heartbeat()
        poses.append(animator.target())
    return poses


def laid_down(events: list[tuple[Any, ...]]) -> bool:
    """The last calls of a soft stop: the head lies down, then the motors go off."""
    return [event[0] for event in events[-2:]] == ["lie down", "torque"] and events[-1] == ("torque", False)


def tone(level: float, seconds: float, rate: int = 16000) -> bytes:
    """A steady tone, 16-bit mono at `rate`, `level` of full scale."""
    n = int(seconds * rate)
    return struct.pack(f"<{n}h", *(int(level * 32767 * math.sin(2 * math.pi * 220 * i / rate)) for i in range(n)))


class ToneSource(SilenceSource):
    """A microphone that hears a steady tone, in real time: once woken, sound goes out."""

    async def read(self) -> bytes:
        frame = await super().read()
        return tone(0.1, len(frame) // 2 / 48000, 48000)


def linked(clock: Clock, behavior: Behavior = Behavior.IDLE, **options: Any) -> Animator:
    """An animator over a recording robot, linked to a core that just spoke, showing `behavior`."""
    animator = Animator(SafeRobot(RecordingRobot()), clock=clock, **options)
    animator.connected(True)
    animator.behavior(behavior)
    return animator
