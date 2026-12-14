"""The Reachy body: keeps the latest intents and animates the robot at 30 Hz, on the device.

Safety never depends on the network: the loop runs locally and rests the robot when the link to the core is down, or
when nothing (intent or audio) has been heard from it for `watchdog_s`, so a frozen core cannot leave the head
mid-gesture. The head shows whether anything occupies the device (`Body.engaged`: the conversation, a call, a person
watching, a picture being taken, a tool running): it rises the moment something does, while the microphone already goes
to the core, and lowers once nothing does. Asked to identify itself, it wiggles its antennas for a moment, even at rest
(a device waiting to be paired has no link yet). It shows what became of a turn without a word (`acknowledge`): heard
and at work, it tilts its head and lifts its antennas (not over a gesture still under way: it may come again while the
answer is slow); a quick action done, it nods; no answer, it shakes its head.

The assistant moves it too, through its tools (`tools.py`): `show` a gesture or an expression, which returns
once it has been shown, after the head has risen when it has to. Each is a target like any other, through `SafeRobot`.
While the core waits for that result it may stay silent: a move it asked for counts as hearing from it, so the
watchdog does not cut it (a move lasts seconds, and the tool's own timeout bounds the wait); a lost link still rests
the robot at once, and the move fails, as it does when another move takes its place.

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
from dataclasses import dataclass

from nestor_satellite import Behavior, Body, Expression, Meaning, Use

from nestor_reachy.gaze import AHEAD, Ears, Eyes, Gaze
from nestor_reachy.pose import (
    EXPRESSION_S,
    IDENTIFY_S,
    RATE_HZ,
    REST,
    Gesture,
    Pose,
    identify,
    pose,
)
from nestor_reachy.robot import SafeRobot

logger = logging.getLogger(__name__)

HEAR_HZ = 10  # direction of arrival readings per second, while awake
LOOK_HZ = 4  # face detections per second, while awake

type Shown = Gesture | Expression

ACKNOWLEDGED = {Meaning.HEARD: Gesture.TILT, Meaning.DONE: Gesture.NOD, Meaning.FAILED: Gesture.SHAKE}


@dataclass(slots=True)
class _Move:
    """A gesture or an expression, from `at`. A `held` one is the robot's own (asked by the assistant, or
    an acknowledgement): it waits for the head to rise. The core's expressions go with its words: never held."""

    shown: Shown
    at: float
    held: bool

    @property
    def end(self) -> float:
        return self.at + (self.shown.duration if isinstance(self.shown, Gesture) else EXPRESSION_S)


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
        self._moves: dict[type[Shown], _Move] = {}  # the latest gesture and expression
        self._showing = 0  # moves asked by the assistant, still being shown
        self._beat_at: float | None = None
        self._heard_at: float | None = None
        self._identify_at: float | None = None
        self._linked = False
        self._loops: list[asyncio.Task[None]] = []
        self._closed = False
        self.lost = False

    # Intents, from the network loop: they only update the state.

    def behavior(self, behavior: Behavior) -> None:
        self._behavior = behavior

    def expression(self, expression: Expression, intensity: float) -> None:
        self._moves[Expression] = _Move(expression, self._clock(), held=False)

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

    def acknowledge(self, meaning: Meaning) -> None:
        now = self._clock()
        if meaning is Meaning.HEARD and self._gesturing(now):
            return  # still at work: no tilt over a gesture already shown
        self._moves[Gesture] = _Move(ACKNOWLEDGED[meaning], now, held=True)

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
        """The watchdog holds the robot at rest: no link, or a silent core (not while it waits for a move it asked)."""
        silent = not self._showing and (self._heard_at is None or self._clock() - self._heard_at > self._watchdog_s)
        return not self._linked or silent

    @property
    def awake(self) -> bool:
        """Awake to the conversation, linked and heard from: the head follows who speaks."""
        return Use.VOICE in self._uses and not self.resting

    async def show(self, shown: Shown) -> None:
        """The assistant's own move: a gesture or an expression, from now; returns once it has been shown on
        the robot (later when the head first has to rise). Raises `RuntimeError` when it is not shown to its end: the
        motors are off (an emergency stop, a lost robot, the driver stopping), the link to the core is lost, or another
        move took its place."""
        move = self._moves[type(shown)] = _Move(shown, self._clock(), held=True)
        self._showing += 1
        try:
            while not self._robot.holding or self._clock() < move.end:
                if self.lost or self._closed or self._robot.halted:
                    raise RuntimeError("the robot's motors are off: it cannot move now")
                if not self._linked:
                    raise RuntimeError("the link to the core was lost: the robot went back to rest")
                if self._moves.get(type(shown)) is not move:
                    raise RuntimeError("another move took its place before the end")
                await asyncio.sleep(1 / RATE_HZ)
        finally:
            self._showing -= 1

    def target(self) -> Pose:
        now = self._clock()
        if not self.awake:
            self._gaze.reset()
        if self.resting:
            self._behavior, self._beat_at = Behavior.IDLE, None
            self._moves.clear()
            current = REST
        else:
            gesture, gesture_age = self._moving(Gesture, now)
            expression, expression_age = self._moving(Expression, now)
            current = pose(
                self._behavior,
                now,
                engaged=bool(self._uses),
                engaged_age=None if self._engaged_at is None else now - self._engaged_at,
                expression=expression,
                expression_age=expression_age,
                beat_age=None if self._beat_at is None else now - self._beat_at,
                gesture=gesture,
                gesture_age=gesture_age,
                gaze=self._gaze.at(now) if self.awake else AHEAD,
            )
        return current if self._identify_at is None else identify(current, now - self._identify_at)

    def _gesturing(self, now: float) -> bool:
        """A gesture is still being shown (or waits for the head to rise)."""
        return (gesture := self._moves.get(Gesture)) is not None and now < gesture.end

    def _moving[S: Shown](self, kind: type[S], now: float) -> tuple[S | None, float]:
        """The latest move of this kind, and its age."""
        move = self._moves.get(kind)
        if move is None or not isinstance(move.shown, kind):
            return None, 0.0
        return move.shown, now - move.at

    def dormant(self) -> bool:
        """Unoccupied (or held at rest) for `sleep_after_s`, with nothing to show: time to lie down (P5)."""
        now = self._clock()
        identifying = self._identify_at is not None and now - self._identify_at < IDENTIFY_S
        idle = self.resting or (not self._uses and self._behavior is Behavior.IDLE)
        if not idle or identifying or self._gesturing(now) or self._showing:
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
        self._closed = True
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
        """What the robot was asked to show while the head rose is shown once it is up, from its start; the core's
        expressions went with its words, and are not held back."""
        if self._identify_at is not None:
            self._identify_at += by
        if self._engaged_at is not None:
            self._engaged_at += by
        for move in self._moves.values():
            if move.held:
                move.at += by
