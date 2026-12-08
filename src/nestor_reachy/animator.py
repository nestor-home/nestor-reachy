"""The Reachy body: keeps the latest intents and animates the robot at 30 Hz, on the device.

Safety never depends on the network: the animation loop runs locally and rests the robot when the
link to the core is down, or when nothing has been heard from it (intent or audio) for
`watchdog_s`: a frozen core cannot leave the head mid-gesture. It shows where the microphone stands: asleep or woken
(at once, while the microphone already goes to the core: the motion never delays it). Asked to identify
itself, it wiggles its antennas for a moment, even at rest (while it waits to be paired, the link is not up yet).

The motors follow the safety policy of `SafeRobot`: a soft start before the first gesture (P2), a soft stop when closed
(P3), nothing more once the robot is halted (P4). Asleep or held at rest for `sleep_after_s`, it lies down and turns its
motors off (P5); whatever comes next turns them on again and raises the head.
"""

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable

from nestor_satellite import Behavior, Body, Expression, Waking

from nestor_reachy.pose import IDENTIFY_S, RATE_HZ, REST, Pose, identify, pose
from nestor_reachy.robot import SafeRobot

logger = logging.getLogger(__name__)


class Animator(Body):
    def __init__(
        self,
        robot: SafeRobot,
        *,
        watchdog_s: float = 2.0,
        sleep_after_s: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._robot = robot
        self._watchdog_s = watchdog_s
        self._sleep_after_s = sleep_after_s
        self._dormant_since: float | None = None
        self._clock = clock
        self._behavior = Behavior.IDLE
        self._waking = Waking.ASLEEP
        self._woke_at: float | None = None
        self._expression: Expression | None = None
        self._expression_at = 0.0
        self._beat_at: float | None = None
        self._heard_at: float | None = None
        self._identify_at: float | None = None
        self._linked = False
        self._loop: asyncio.Task[None] | None = None
        self.lost = False

    # Intents, from the network loop: they only update the state.

    def behavior(self, behavior: Behavior) -> None:
        self._behavior = behavior

    def expression(self, expression: Expression, intensity: float) -> None:
        self._expression, self._expression_at = expression, self._clock()

    def beat(self) -> None:
        self._beat_at = self._clock()

    def waking(self, state: Waking) -> None:
        self._waking = state
        self._woke_at = self._clock() if state is Waking.AWAKE else None
        if state is not Waking.AWAKE and self._behavior in (Behavior.LISTENING, Behavior.THINKING):
            self._behavior = Behavior.IDLE  # they end with the microphone; its voice goes on speaking

    def identify(self) -> None:
        self._identify_at = self._clock()

    def heartbeat(self) -> None:
        self._heard_at = self._clock()

    def connected(self, up: bool) -> None:
        self._linked = up
        if up:
            self._heard_at = self._clock()

    # The animation, on the device.

    @property
    def resting(self) -> bool:
        """The watchdog holds the robot at rest: no link, or a silent core."""
        silent = self._heard_at is None or self._clock() - self._heard_at > self._watchdog_s
        return not self._linked or silent

    def target(self) -> Pose:
        now = self._clock()
        if self.resting:
            self._behavior, self._expression, self._beat_at = Behavior.IDLE, None, None
            current = REST
        else:
            current = pose(
                self._behavior,
                now,
                waking=self._waking,
                woke_age=None if self._woke_at is None else now - self._woke_at,
                expression=self._expression,
                expression_age=now - self._expression_at,
                beat_age=None if self._beat_at is None else now - self._beat_at,
            )
        return current if self._identify_at is None else identify(current, now - self._identify_at)

    def dormant(self) -> bool:
        """Asleep (or held at rest) for `sleep_after_s`, with nothing to show: time to lie down (P5)."""
        now = self._clock()
        identifying = self._identify_at is not None and now - self._identify_at < IDENTIFY_S
        idle = self.resting or (self._waking is Waking.ASLEEP and self._behavior is Behavior.IDLE)
        if not idle or identifying:
            self._dormant_since = None
            return False
        if self._dormant_since is None:
            self._dormant_since = now
        return now - self._dormant_since >= self._sleep_after_s

    async def start(self) -> None:
        self._loop = asyncio.create_task(self._animate(), name="reachy animation")

    async def close(self) -> None:
        """P3: the loop stopped, the head lies down and the motors go off (a lost robot is released all the same)."""
        if self._loop is not None:
            self._loop.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._loop
        await self._robot.close()

    async def _animate(self) -> None:
        try:
            while not self._robot.halted:  # P4: nothing moves again
                if self.dormant():
                    await self._robot.rest()
                elif not self._robot.holding:  # P2, P5: the head rises first, the gestures wait for it
                    began = self._clock()
                    await self._robot.start()
                    self._postpone(self._clock() - began)
                else:
                    await self._robot.set_target(self.target())
                await asyncio.sleep(1 / RATE_HZ)
            logger.warning("Reachy Mini halted: its motors stay off until the driver starts again")
        except Exception as error:  # the body is optional: lose it, not the conversation
            logger.warning("Reachy Mini lost (%s): the satellite goes on without a body", error)
            self.lost = True
            with contextlib.suppress(Exception):
                await self._robot.rest()  # whatever is left of it lies down, its motors off

    def _postpone(self, by: float) -> None:
        """The wiggle and the perk asked while the head rose are shown once it is up, from their start."""
        if self._identify_at is not None:
            self._identify_at += by
        if self._woke_at is not None:
            self._woke_at += by
