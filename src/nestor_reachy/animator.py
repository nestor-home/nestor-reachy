"""The Reachy body: keeps the latest intents and animates the robot at 30 Hz, on the device.

Safety never depends on the network: the loop runs locally and rests the robot when the link to the core is down, or
when nothing (intent or audio) has been heard from it for `watchdog_s`, so a frozen core cannot leave the head
mid-gesture.

How far it turns to people (`pose.Stance`) follows what occupies it (`Body.engaged`). Woken (`Use.VOICE` alone), it
glances, silently (a sound would cover a request said in the same breath): the antennas rise and the head barely
lifts, through the first answer and the listening that follows. Without a second turn it goes back to sleep. When the
conversation goes on (`Use.CONVERSATION`), or anything else occupies it (a call, a person watching, a picture being
taken, a tool running), the head comes up and follows the person. What became of a turn
(`acknowledge`) is the SDK's sounds alone: no gesture. While its voice plays, the head sways with its loudness
(`played`, from the speaker).

The assistant moves it too, through its tools (`tools.py`): `show` a gesture or an expression, which returns
once it has been shown, after the head has risen when it has to. Each is a target like any other, through `SafeRobot`.
While the core waits for that result it may stay silent: a move it asked for counts as hearing from it, so the
watchdog does not cut it (a move lasts seconds, and the tool's own timeout bounds the wait); a lost link still rests
the robot at once, and the move fails, as it does when another move takes its place. Moves are silent: the
assistant's voice always comes first.

The motors follow the safety policy of `SafeRobot`: a soft start before the first gesture (P2), a soft stop when closed
(P3), nothing more once halted (P4). Which motors it needs (`robot.Power`) is decided in one place (`_wanted`), from
what occupies it. Asleep or held at rest for `sleep_after_s`, it lies down and turns its motors off (P5). A glance then
turns on the antennas alone: they rise at once, the head stays lying, and the 2 s or so of raising it are spent only
when the conversation goes on (or anything else needs the head); without one, the antennas fold and lose their power
again as soon as it sleeps, not `sleep_after_s` later. Lying, it rises to speak unprompted (an announcement), not to
answer a glance.

Awake to the conversation, with `ears` (the microphone array), it attends to the person who woke it (`gaze.py`): the
head turns to them, then onto their face with `eyes`, never toward another voice; the array listens toward them
(`Ears.focus`) until it sleeps. The senses are read only while awake and linked, `HEAR_HZ` and `LOOK_HZ` times a second;
otherwise the head looks ahead and the array listens all around. No voice is followed while its speaker plays (what it
really plays, not silence: its voice or the SDK's sounds), faces still are. The camera looks for faces only while the
head's motors are on: lying, it sees the body, not people."""

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from nestor_satellite import Behavior, Body, Expression, Use

from nestor_reachy.gaze import AHEAD, Ears, Eyes, Gaze
from nestor_reachy.motion import Follower, Loudness
from nestor_reachy.pose import (
    ASLEEP,
    EXPRESSIONS,
    FULL,
    GESTURES,
    GLANCE,
    IDENTIFY,
    RATE_HZ,
    REST,
    SLEEP,
    Clip,
    Gesture,
    Pose,
    Stance,
    attitude,
    base,
    sway,
)
from nestor_reachy.robot import STALL_S, Power, SafeRobot

logger = logging.getLogger(__name__)

HEAR_HZ = 10  # direction of arrival readings per second, while awake
LOOK_HZ = 4  # face detections per second, while awake
FOCUS_DEAD_ZONE_DEG = 8.0  # the array listens toward the person again once they are this far from where it did

type Shown = Gesture | Expression


@dataclass(slots=True)
class _Move:
    """A gesture or an expression, from `at`. A `held` one is the robot's own (asked by the assistant): it waits for
    the head to rise. The core's expressions go with its words: never held."""

    clip: Clip
    at: float
    held: bool

    @property
    def end(self) -> float:
        return self.at + self.clip.duration


class Animator(Body):
    def __init__(
        self,
        robot: SafeRobot,
        *,
        watchdog_s: float = 2.0,
        sleep_after_s: float = 300.0,
        ears: Ears | None = None,
        eyes: Eyes | None = None,
        expressions: Mapping[Expression, Clip] = EXPRESSIONS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._robot = robot
        self._ears, self._eyes = ears, eyes
        self._expressions = expressions
        self._gaze = Gaze()
        self._follower = Follower(REST)
        self._loudness = Loudness()
        self._watchdog_s = watchdog_s
        self._sleep_after_s = sleep_after_s
        self._dormant_since: float | None = None
        self._unprompted = False  # it speaks while asleep: not an answer to a wake
        self._clock = clock
        self._behavior = Behavior.IDLE
        self._uses: frozenset[Use] = frozenset()
        self._moves: dict[type[Shown], _Move] = {}  # the latest gesture and expression
        self._showing = 0  # moves asked by the assistant, still being shown
        self._heard_at: float | None = None
        self._identify_at: float | None = None
        self._framed_at: float | None = None
        self._head = (0.0, 0.0)  # where the head looks (yaw, pitch): where it was last sent, or lying
        self._focused: float | None = None  # the direction the array listens toward, from the head
        self._linked = False
        self._loops: list[asyncio.Task[None]] = []
        self._closed = False
        self.lost = False

    # Intents, from the network loop: they only update the state.

    def behavior(self, behavior: Behavior) -> None:
        if behavior is not self._behavior:
            self._unprompted = behavior is Behavior.SPEAKING and self.stance is ASLEEP
        self._behavior = behavior

    def expression(self, expression: Expression, intensity: float) -> None:
        self._begin(expression, held=False)

    def engaged(self, uses: frozenset[Use]) -> None:
        if Use.VOICE in uses and Use.VOICE not in self._uses:  # a wake: the person who woke it is placed anew
            self._gaze.reset(self._clock())
        self._uses = uses
        if Use.VOICE not in uses and self._behavior in (Behavior.LISTENING, Behavior.THINKING):
            self._behavior = Behavior.IDLE  # they end with the microphone; its voice goes on speaking

    def identify(self) -> None:
        self._identify_at = self._clock()

    def heartbeat(self) -> None:
        self._heard_at = self._clock()

    def connected(self, up: bool) -> None:
        self._linked = up
        if up:
            self._heard_at = self._clock()

    def played(self, pcm: bytes, rate: int) -> None:
        """What its speaker plays (16-bit mono at `rate`): the head sways with its loudness as it is heard."""
        self._loudness.played(pcm, rate, self._clock())

    # The animation, on the device.

    @property
    def resting(self) -> bool:
        """The watchdog holds the robot at rest: no link, or a silent core (not while it waits for a move it asked)."""
        silent = not self._showing and (self._heard_at is None or self._clock() - self._heard_at > self._watchdog_s)
        return not self._linked or silent

    @property
    def awake(self) -> bool:
        """Awake to the conversation, linked and heard from: it attends to the person who woke it."""
        return Use.VOICE in self._uses and not self.resting

    @property
    def stance(self) -> Stance:
        """How far it turns to people: up while anything but the voice alone occupies it (the conversation going on, a
        call...), a glance from the wake until it sleeps, asleep otherwise."""
        if self._uses - {Use.VOICE}:
            return FULL
        return GLANCE if Use.VOICE in self._uses else ASLEEP

    async def show(self, shown: Shown) -> None:
        """The assistant's own move: a gesture or an expression, from now; returns once it has been shown on
        the robot (later when the head first has to rise; on the antennas alone in a glance). Raises `RuntimeError`
        when it is not shown to its end: the motors are off (an emergency stop, a lost robot, the driver stopping), the
        link to the core is lost, or another move took its place."""
        move = self._begin(shown, held=True)
        self._showing += 1
        try:
            while self._robot.power not in (Power.UP, Power.ANTENNAS) or self._clock() < move.end:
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
        dt = 0.0 if self._framed_at is None else min(max(0.0, now - self._framed_at), STALL_S)
        self._framed_at = now
        if self.resting:
            self._behavior = Behavior.IDLE
            self._moves.clear()
            self._follower.reset(REST)
            current = REST
        else:
            stance = self.stance
            posture = base(stance) + attitude(self._behavior, now, stance)
            yaw, pitch = self._gaze.target if self.awake else AHEAD
            gaze = Pose(yaw=yaw, pitch=0.0 if pitch is None else pitch - posture.pitch)  # a face: pointed at
            goal = posture + gaze.scaled(stance.head)
            current = self._follower.step(goal, dt) + sway(self._loudness.at(now), now)
            for move in self._moves.values():
                current = current + move.clip.at(now - move.at)
        if self._identify_at is not None:
            current = current + IDENTIFY.at(now - self._identify_at)
        current = current.clamped()
        up = self._robot.power is Power.UP  # otherwise the head lies where it lay down
        self._head = (current.yaw, current.pitch) if up else (SLEEP.yaw, SLEEP.pitch)
        return current

    def _begin(self, shown: Shown, *, held: bool) -> _Move:
        clip = GESTURES[shown] if isinstance(shown, Gesture) else self._expressions[shown]
        self._moves[type(shown)] = move = _Move(clip, self._clock(), held)
        return move

    def _gesturing(self, now: float) -> bool:
        """A gesture is still being shown (or waits for the head to rise)."""
        return (gesture := self._moves.get(Gesture)) is not None and now < gesture.end

    def _identifying(self, now: float) -> bool:
        return self._identify_at is not None and now - self._identify_at < IDENTIFY.duration

    def dormant(self) -> bool:
        """Unoccupied (or held at rest) for `sleep_after_s`, with nothing to show: time to lie down (P5)."""
        now = self._clock()
        idle = self.resting or (not self._uses and self._behavior is Behavior.IDLE)
        if not idle or self._identifying(now) or self._gesturing(now) or self._showing:
            self._dormant_since = None
            return False
        if self._dormant_since is None:
            self._dormant_since = now
        return now - self._dormant_since >= self._sleep_after_s

    def _wanted(self, power: Power) -> Power:
        """The motors it needs, from those it has. Held at rest (no link, a silent core) for `sleep_after_s`, none,
        whatever occupies it. Otherwise the head up for a conversation (or anything but the voice alone), or asleep,
        for a move the assistant asked or for speaking unprompted. The antennas alone, lying, for a glance or to
        identify itself: up, the head stays up. The head up, it lies down once dormant (P5); the antennas alone, they
        fold at once."""
        dormant = self.dormant()  # every frame: its time counts again from whenever it was not
        if dormant and self.resting:
            return Power.OFF
        stance = self.stance
        unprompted = self._unprompted and self._behavior is Behavior.SPEAKING
        if stance is FULL or (stance is ASLEEP and (self._showing or unprompted)):
            return Power.UP
        if power in (Power.UP, Power.ON):
            return Power.OFF if dormant else Power.UP
        return Power.ANTENNAS if stance is GLANCE or self._identifying(self._clock()) else Power.OFF

    async def start(self) -> None:
        self._loops.append(asyncio.create_task(self._animate(), name="reachy animation"))
        if self._ears is not None:
            self._loops.append(asyncio.create_task(self._hear(self._ears), name="reachy ears"))
            if self._eyes is not None:
                self._loops.append(asyncio.create_task(self._look(self._eyes), name="reachy eyes"))

    async def close(self) -> None:
        """P3: the loops stopped, the head lies down and the motors go off (a lost robot is released all the same);
        the array listens all around again."""
        self._closed = True
        for loop in self._loops:
            loop.cancel()
        await asyncio.gather(*self._loops, return_exceptions=True)
        if self._ears is not None:
            with contextlib.suppress(Exception):
                if self._focused is not None:
                    await self._ears.unfocus()
                await self._ears.close()
        await self._robot.close()

    async def _animate(self) -> None:
        try:
            robot = self._robot
            while not robot.halted:  # P4: nothing moves again
                power = robot.power
                wanted = self._wanted(power)
                began = self._clock()
                if wanted is power:
                    await robot.set_target(self.target())
                elif wanted is Power.OFF:
                    await robot.rest()  # P3, P5: what it is asked meanwhile waits for it to lie down
                    self._postpone(self._clock() - began)
                elif wanted is Power.ANTENNAS:
                    await robot.perk()  # P5: a glance after a long sleep, or identifying itself
                else:  # P2, P5: the head rises first, the gestures wait for it
                    await robot.start()
                    self._follower.reset(REST)
                    self._postpone(self._clock() - began)
                await asyncio.sleep(1 / RATE_HZ)
            logger.warning("Reachy Mini halted: its motors stay off until the driver starts again")
        except Exception as error:  # the body is optional: lose it, not the conversation
            logger.warning("Reachy Mini lost (%s): the satellite goes on without a body", error)
            self.lost = True
            with contextlib.suppress(Exception):
                await self._robot.rest()  # whatever is left of it lies down, its motors off

    async def _hear(self, ears: Ears) -> None:
        """Awake, where the person's voice comes from (not while its speaker is heard), and the array listening
        toward them; asleep, all around."""
        while not self.lost:
            await asyncio.sleep(1 / HEAR_HZ)
            if not self.awake:
                if self._focused is not None:
                    self._focused = None
                    await ears.unfocus()
                continue
            if not self._loudness.sounding(self._clock()):  # not its own
                direction = await ears.voice()
                if direction is not None and self.awake:
                    self._gaze.heard(direction, self._head, self._clock())
            person = self._gaze.person
            if person is not None and self.awake:
                toward = person[0] - self._head[0]
                if self._focused is None or abs(toward - self._focused) > FOCUS_DEAD_ZONE_DEG:
                    self._focused = toward
                    await ears.focus(toward)
        if self._focused is not None:  # the body lost: the array listens all around again
            self._focused = None
            await ears.unfocus()

    async def _look(self, eyes: Eyes) -> None:
        """Awake, the faces in sight, once the person who woke it is placed and the head's motors are on."""
        while not self.lost:
            await asyncio.sleep(1 / LOOK_HZ)
            if self.awake and self._gaze.person is not None and self._robot.power is Power.UP:
                faces = await eyes.faces()
                if self.awake:
                    self._gaze.saw(faces, self._head)

    def _postpone(self, by: float) -> None:
        """What the robot was asked to show while the head rose or lay down is shown once it is still, from its start
        (anything asked before had ended, or it would not have lain down); the core's expressions went with its words,
        and are not held back."""
        if self._identify_at is not None:
            self._identify_at += by
        for move in self._moves.values():
            if move.held:
                move.at += by
