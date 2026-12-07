"""The motors behind a small port, and the only way to reach them: `SafeRobot` holds the motor safety policy.

- P1. Every target is clamped to `Limits` and moves no faster than `Speeds`: the head catches up in a straight line.
- P2. Started, the motors are turned on (the SDK pins their targets to the present pose first), then the head goes
  from where it is to rest in minimum jerk, in 2 s or longer when the way is long: its peak speed stays under
  `Speeds`, wherever a hand left it. The body is never turned.
- P3. Closed (end of the program, a stop signal, a caught crash), the head lies down in the SDK's sleep pose in 2 s
  or longer when the way is long, as in P2, then the motors are turned off, even when lying down failed: the robot is
  limp and can be handled. The daemon turns the motors on when it starts: until they are off, they may be on.
- P4. `halt` turns the motors off at once, with no motion; nothing turns them on again until the program restarts,
  not even a command that was in flight when it came.
- P5. `rest` lays the head down and turns the motors off; `start` raises it again as in P2. No target is sent
  before the head has risen.
- P6. `connect` drives a physical robot only with `motors=True`; the MuJoCo twin always, through the same policy.

The `reachy-mini` SDK (extra `reachy`) is imported only when connecting.
"""

import asyncio
import contextlib
import logging
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlsplit

import httpx

from nestor_reachy.pose import LIMITS, REST, SLEEP, SPEEDS, Limits, Pose, Speeds, toward, travel_s

logger = logging.getLogger(__name__)

DAEMON = "http://127.0.0.1:8000"
SOFT_S = 2.0  # P2, P3: the shortest time the head takes to rise to rest or to lie down
MIN_JERK_PEAK = 1.875  # a minimum jerk move's peak speed, over its average one
STALL_S = 0.1  # P1: a late frame moves the head as if it came this late at most


class Robot(ABC):
    """The motors as the SDK drives them; calls block until done and raise when the robot is lost."""

    @abstractmethod
    async def present(self) -> Pose:
        """Where the head and antennas are now, motors on or off."""

    @abstractmethod
    async def set_target(self, pose: Pose) -> None:
        """Send a head and antennas target, reached at once."""

    @abstractmethod
    async def goto(self, pose: Pose, duration_s: float) -> None:
        """Move to `pose` in `duration_s`, in minimum jerk, without turning the body."""

    @abstractmethod
    async def lie_down(self, duration_s: float) -> None:
        """Move to the SDK's sleep pose in `duration_s`, in minimum jerk, without turning the body."""

    @abstractmethod
    async def torque(self, on: bool) -> None:
        """Turn the motors on or off (on, they first hold the present pose)."""

    @abstractmethod
    async def close(self) -> None:
        """Release the connection."""


class SafeRobot:
    """Whatever computed the pose, the motors never get a target beyond `limits` nor faster than `speeds`.

    Every command goes through `_command`, one at a time and in order: it is carried out to the end even when its
    caller is cancelled (a motion half sent would leave the motors on), and once halted none is sent; one that was in
    flight when the halt came is followed by the motors off again."""

    def __init__(
        self,
        robot: Robot,
        limits: Limits = LIMITS,
        speeds: Speeds = SPEEDS,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._robot, self._limits, self._speeds, self._clock = robot, limits, speeds, clock
        self._at: Pose | None = None  # the last target, while the motors hold it
        self._sent_at = 0.0
        self._powered = True  # the motors may be on: not yet turned off (the daemon turns them on when it starts)
        self._turn = asyncio.Lock()  # one command at a time, in the order asked
        self._commands: set[asyncio.Task[Any]] = set()  # carried out even when their callers are gone
        self._halting: asyncio.Future[None] | None = None
        self.halted = False

    @property
    def holding(self) -> bool:
        """The motors are on and hold the last target: the next one is sent at once."""
        return self._at is not None

    async def start(self) -> None:
        """P2: the motors on, then the head from where it is to rest, no faster than `speeds` at its peak."""
        self._powered = True  # from the moment it is asked: a soft stop then turns them off, whatever came next
        present = await self._command(self._robot.present)
        if present is None:  # halted
            return
        await self._command(lambda: self._robot.torque(True))
        await self._command(lambda: self._robot.goto(REST, self._soft_s(present, REST)))
        if not self.halted:
            self._at, self._sent_at = REST, self._clock()

    async def set_target(self, pose: Pose) -> None:
        """P1; nothing is sent until `start` has raised the head (P2, P5)."""
        if self._at is None:
            return
        now = self._clock()
        step = toward(self._at, pose.clamped(self._limits), min(now - self._sent_at, STALL_S), self._speeds)
        if step != self._at:
            await self._command(lambda: self._robot.set_target(step))
        if not self.halted:
            self._at, self._sent_at = step, now

    async def rest(self) -> None:
        """P3, P5: the head lies down, no faster than `speeds` at its peak, then the motors are off."""
        self._at = None
        if not self._powered:
            return
        try:
            present = await self._command(self._robot.present)
            if present is not None:
                await self._command(lambda: self._robot.lie_down(self._soft_s(present, SLEEP)))
        finally:  # lying down failed or not, the motors go off
            await self._command(lambda: self._robot.torque(False))
            if not self.halted:
                self._powered = False

    def halt(self) -> None:
        """P4: the motors off now, without a motion, for good. Latched at once: nothing is sent after this call."""
        if not self.halted:
            self.halted, self._at = True, None
            self._halting = asyncio.ensure_future(self._robot.torque(False))

    async def close(self) -> None:
        """P3, then the connection released; a lost robot is released all the same."""
        with contextlib.suppress(Exception):
            await self.rest()
        if self._halting is not None:
            await asyncio.gather(self._halting, return_exceptions=True)
        await self._robot.close()

    def _soft_s(self, start: Pose, end: Pose) -> float:
        """A minimum jerk move from `start` to `end` in `SOFT_S` or longer: its peak speed stays under `speeds`."""
        return max(SOFT_S, MIN_JERK_PEAK * travel_s(start, end, self._speeds))

    async def _command[T](self, send: Callable[[], Awaitable[T]]) -> T | None:
        """Send one command after those asked before, to its end; what it returned, or `None` once halted."""
        command = asyncio.ensure_future(self._in_turn(send))
        self._commands.add(command)
        command.add_done_callback(self._commands.discard)
        return await asyncio.shield(command)

    async def _in_turn[T](self, send: Callable[[], Awaitable[T]]) -> T | None:
        async with self._turn:
            if self.halted:
                return None
            try:
                result = await send()
            finally:
                if self.halted:  # the halt came while this was being sent: it wins
                    await self._robot.torque(False)
            return None if self.halted else result


class ReachyMiniRobot(Robot):
    """A `reachy_mini.ReachyMini` connection; calls block, so they run in a thread."""

    def __init__(self, mini: Any) -> None:
        self._mini = mini

    async def present(self) -> Pose:
        def read() -> Pose:
            head = self._mini.get_current_head_pose()  # 4x4, rotated as `create_head_pose` does
            right, left = self._mini.get_present_antenna_joint_positions()
            roll = math.atan2(head[2][1], head[2][2])
            pitch = -math.asin(max(-1.0, min(1.0, head[2][0])))
            yaw = math.atan2(head[1][0], head[0][0])
            return Pose(*map(math.degrees, (roll, pitch, yaw)), float(head[2][3]) * 1000, (float(right), float(left)))

        return await asyncio.to_thread(read)

    async def set_target(self, pose: Pose) -> None:
        await asyncio.to_thread(lambda: self._mini.set_target(head=_head(pose), antennas=list(pose.antennas)))

    async def goto(self, pose: Pose, duration_s: float) -> None:
        await asyncio.to_thread(self._mini.goto_target, head=_head(pose), antennas=list(pose.antennas),
                                duration=duration_s, body_yaw=None)  # fmt: skip

    async def lie_down(self, duration_s: float) -> None:
        from reachy_mini.reachy_mini import SLEEP_ANTENNAS_JOINT_POSITIONS, SLEEP_HEAD_POSE

        await asyncio.to_thread(self._mini.goto_target, head=SLEEP_HEAD_POSE, antennas=SLEEP_ANTENNAS_JOINT_POSITIONS,
                                duration=duration_s, body_yaw=None)  # fmt: skip

    async def torque(self, on: bool) -> None:
        await asyncio.to_thread(self._mini.enable_motors if on else self._mini.disable_motors)

    async def close(self) -> None:
        with contextlib.suppress(Exception):
            await asyncio.to_thread(self._mini.__exit__, None, None, None)


def _head(pose: Pose) -> Any:
    from reachy_mini.utils import create_head_pose

    return create_head_pose(z=pose.z, roll=pose.roll, pitch=pose.pitch, yaw=pose.yaw, mm=True, degrees=True)


async def connect(
    url: str = DAEMON, *, motors: bool = False, transport: httpx.AsyncBaseTransport | None = None
) -> SafeRobot | None:
    """The Reachy Mini behind a local daemon, or `None` (logged): no daemon, a physical robot without `motors`, or
    the SDK missing. Without a body, the satellite still speaks and listens."""
    try:
        async with httpx.AsyncClient(base_url=url, timeout=2, transport=transport) as http:
            status = (await http.get("/api/daemon/status")).json()
    except (httpx.HTTPError, ValueError):
        logger.warning("no Reachy Mini daemon at %s: running without a body (start one with `nestor-reachy twin`)", url)
        return None
    if status.get("simulation_enabled") is not True and not motors:
        logger.warning("the daemon at %s drives a physical robot: its motors move only with --motors", url)
        return None
    try:
        from reachy_mini import ReachyMini
    except ImportError:
        logger.warning("the reachy-mini SDK is missing (`pip install nestor-reachy[reachy]`): running without a body")
        return None
    daemon = urlsplit(url)
    try:
        mini = await asyncio.to_thread(
            ReachyMini, host=daemon.hostname, port=daemon.port or 8000, connection_mode="localhost_only",
            spawn_daemon=False, media_backend="no_media", automatic_body_yaw=False, timeout=5,
        )  # fmt: skip
    except Exception as error:
        logger.warning("could not connect to the Reachy Mini (%s): running without a body", error)
        return None
    return SafeRobot(ReachyMiniRobot(mini))


async def stop(url: str = DAEMON, *, transport: httpx.AsyncBaseTransport | None = None) -> bool:
    """P4 from outside: the daemon turns the motors off now, whatever drives them. Whether it did."""
    try:
        async with httpx.AsyncClient(base_url=url, timeout=2, transport=transport) as http:
            return (await http.post("/api/motors/set_mode/disabled")).is_success
    except httpx.HTTPError:
        return False
