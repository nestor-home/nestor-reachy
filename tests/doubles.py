"""A recording robot, a manual clock, and an animator linked to the core."""

import asyncio
from typing import Any

from nestor_satellite import Behavior

from nestor_reachy import Animator, Pose, Robot, SafeRobot


class RecordingRobot(Robot):
    """The motors as calls: every target, and every motion or torque change in `events`, in order."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.targets: list[Pose] = []
        self.events: list[tuple[Any, ...]] = []
        self.closed = False
        self.moving: asyncio.Event | None = None  # set: a goto waits for it before returning

    async def set_target(self, pose: Pose) -> None:
        self._check()
        self.targets.append(pose)

    async def goto(self, pose: Pose, duration_s: float) -> None:
        self._check()
        self.events.append(("goto", pose, duration_s))
        if self.moving is not None:
            await self.moving.wait()

    async def lie_down(self, duration_s: float) -> None:
        self._check()
        self.events.append(("lie down", duration_s))

    async def torque(self, on: bool) -> None:
        self._check()
        self.events.append(("torque", on))

    async def close(self) -> None:
        self.closed = True

    def _check(self) -> None:
        if self.fail:
            raise ConnectionError("the daemon is gone")


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def linked(clock: Clock, behavior: Behavior = Behavior.IDLE) -> Animator:
    """An animator over a recording robot, linked to a core that just spoke, showing `behavior`."""
    animator = Animator(SafeRobot(RecordingRobot()), clock=clock)
    animator.connected(True)
    animator.behavior(behavior)
    return animator
