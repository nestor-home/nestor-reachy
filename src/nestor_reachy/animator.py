"""The Reachy body: keeps the latest intents and animates the robot at 30 Hz, on the device.

Safety never depends on the network: the loop runs locally and rests the robot when the link to the core is down, or
when nothing (intent or audio) has been heard from it for `watchdog_s`, so a frozen core cannot leave the head
mid-gesture. The head shows whether anything occupies the device (`Body.engaged`: the conversation, a call, a person
watching, a picture being taken, a tool running): it rises the moment something does, while the microphone already goes
to the core, and lowers once nothing does. Asked to identify itself, it wiggles its antennas for a moment, even at rest
(a device waiting to be paired has no link yet). A quick action done for a person, it nods (`acknowledge`).

The assistant moves it too, through its tools (`tools.py`): `show` a gesture, an expression or a glance, which returns
once it has been shown. Each is a target like any other, through `SafeRobot`.

The motors follow the safety policy of `SafeRobot`: a soft start before the first gesture (P2), a soft stop when
closed (P3), nothing more once halted (P4). Asleep or held at rest for `sleep_after_s`, it lies down and turns its
motors off (P5); whatever comes next turns them on again and raises the head.

Awake to the conversation, with `ears` (the microphone array's direction of arrival), the head turns toward who
speaks, then onto their face with `eyes` (see `gaze.py`): the senses are read only while awake and linked, `HEAR_HZ`
and `LOOK_HZ` times a second; otherwise the head looks ahead again and nothing is read. While it speaks, its own voice
comes from its own speaker: the voice is not followed then, faces still are.
"""

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable

from nestor_satellite import Behavior, Body, Expression, Use

from nestor_reachy.gaze import AHEAD, Ears, Eyes, Gaze
from nestor_reachy.pose import (
    EXPRESSION_S,
    GLANCE_S,
    IDENTIFY_S,
    RATE_HZ,
    REST,
    Direction,
    Gesture,
    Pose,
    identify,
    pose,
)
from nestor_reachy.robot import SafeRobot

logger = logging.getLogger(__name__)

HEAR_HZ = 10  # direction of arrival readings per second, while awake
LOOK_HZ = 4  # face detections per second, while awake


class Animator(Body):
    def __init__(
        self,
        robot: SafeRobot,
        *,
        watchdog_s: float = 2.0,
        sleep_after_s: float = 300.0,
        ears: Ears | None = None,
        eyes: Eyes | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._robot = robot
        self._ears, self._eyes = ears, eyes
        self._gaze = Gaze()
        self._watchdog_s = watchdog_s
        self._sleep_after_s = sleep_after_s
        self._dormant_since: float | None = None
        self._clock = clock
        self._behavior = Behavior.IDLE
        self._uses: frozenset[Use] = frozenset()
        self._engaged_at: float | None = None
        self._expression: Expression | None = None
        self._expression_at = 0.0
        self._gesture: Gesture | None = None
        self._gesture_at = 0.0
        self._glance: Direction | None = None
        self._glance_at = 0.0
        self._beat_at: float | None = None
        self._heard_at: float | None = None
        self._identify_at: float | None = None
        self._linked = False
        self._loops: list[asyncio.Task[None]] = []
        self.lost = False

    # Intents, from the network loop: they only update the state.

    def behavior(self, behavior: Behavior) -> None:
        self._behavior = behavior

    def expression(self, expression: Expression, intensity: float) -> None:
        self._expression, self._expression_at = expression, self._clock()

    def beat(self) -> None:
        self._beat_at = self._clock()

    def engaged(self, uses: frozenset[Use]) -> None:
        if uses and not self._uses:
            self._engaged_at = self._clock()
        elif not uses:
            self._engaged_at = None
        self._uses = uses
        if Use.VOICE not in uses and self._behavior in (Behavior.LISTENING, Behavior.THINKING):
            self._behavior = Behavior.IDLE  # they end with the microphone; its voice goes on speaking

    def acknowledge(self) -> None:
        self._gesture, self._gesture_at = Gesture.NOD, self._clock()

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

    @property
    def awake(self) -> bool:
        """Awake to the conversation, linked and heard from: the head follows who speaks."""
        return Use.VOICE in self._uses and not self.resting

    async def show(self, shown: Gesture | Expression | Direction) -> None:
        """The assistant's own move: a gesture, an expression or a glance, from now; returns once it has been shown
        (later when the head first has to rise). Raises `RuntimeError` when the robot cannot move, or stops moving
        before the end (an emergency stop, a lost robot)."""
        now = self._clock()
        if isinstance(shown, Gesture):
            self._gesture, self._gesture_at = shown, now
        elif isinstance(shown, Expression):
            self._expression, self._expression_at = shown, now
        else:
            self._glance, self._glance_at = shown, now
        while (left := self._showing(shown) - self._clock()) > 0:
            if self.lost or self._robot.halted:
                raise RuntimeError("the robot's motors are off: it cannot move now")
            await asyncio.sleep(min(left, 1 / RATE_HZ))

    def _showing(self, shown: Gesture | Expression | Direction) -> float:
        """When what was shown ends, from its start (pushed back while the head rose)."""
        if isinstance(shown, Gesture):
            return self._gesture_at + shown.duration
        if isinstance(shown, Expression):
            return self._expression_at + EXPRESSION_S
        return self._glance_at + GLANCE_S

    def target(self) -> Pose:
        now = self._clock()
        if not self.awake:
            self._gaze.reset()
        if self.resting:
            self._behavior, self._expression, self._beat_at = Behavior.IDLE, None, None
            self._gesture = self._glance = None
            current = REST
        else:
            current = pose(
                self._behavior,
                now,
                engaged=bool(self._uses),
                engaged_age=None if self._engaged_at is None else now - self._engaged_at,
                expression=self._expression,
                expression_age=now - self._expression_at,
                beat_age=None if self._beat_at is None else now - self._beat_at,
                gesture=self._gesture,
                gesture_age=now - self._gesture_at,
                glance=self._glance,
                glance_age=now - self._glance_at,
                gaze=self._gaze.at(now) if self.awake else AHEAD,
            )
        return current if self._identify_at is None else identify(current, now - self._identify_at)

    def dormant(self) -> bool:
        """Unoccupied (or held at rest) for `sleep_after_s`, with nothing to show: time to lie down (P5)."""
        now = self._clock()
        identifying = self._identify_at is not None and now - self._identify_at < IDENTIFY_S
        gesturing = self._gesture is not None and now - self._gesture_at < self._gesture.duration
        idle = self.resting or (not self._uses and self._behavior is Behavior.IDLE)
        if not idle or identifying or gesturing:
            self._dormant_since = None
            return False
        if self._dormant_since is None:
            self._dormant_since = now
        return now - self._dormant_since >= self._sleep_after_s

    async def start(self) -> None:
        self._loops.append(asyncio.create_task(self._animate(), name="reachy animation"))
        if self._ears is not None:
            self._loops.append(asyncio.create_task(self._hear(self._ears), name="reachy ears"))
            if self._eyes is not None:
                self._loops.append(asyncio.create_task(self._look(self._eyes), name="reachy eyes"))

    async def close(self) -> None:
        """P3: the loops stopped, the head lies down and the motors go off (a lost robot is released all the same)."""
        for loop in self._loops:
            loop.cancel()
        await asyncio.gather(*self._loops, return_exceptions=True)
        if self._ears is not None:
            with contextlib.suppress(Exception):
                await self._ears.close()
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

    async def _hear(self, ears: Ears) -> None:
        """Awake, where the voice comes from; not while it speaks itself."""
        while not self.lost:
            await asyncio.sleep(1 / HEAR_HZ)
            if self.awake and self._behavior is not Behavior.SPEAKING:
                direction = await ears.voice()
                if direction is not None and self.awake:
                    self._gaze.heard(direction, self._clock())

    async def _look(self, eyes: Eyes) -> None:
        """Awake, the faces in sight, once a voice gave a direction."""
        while not self.lost:
            await asyncio.sleep(1 / LOOK_HZ)
            if self.awake and self._gaze.listened:
                faces = await eyes.faces()
                if self.awake:
                    self._gaze.saw(faces)

    def _postpone(self, by: float) -> None:
        """What was asked while the head rose is shown once it is up, from its start."""
        if self._identify_at is not None:
            self._identify_at += by
        if self._engaged_at is not None:
            self._engaged_at += by
        self._gesture_at += by
        self._glance_at += by
        self._expression_at += by
