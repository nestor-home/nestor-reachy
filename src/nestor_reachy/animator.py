"""The Reachy body: keeps the latest intents and animates the robot at 30 Hz, on the device.

Safety never depends on the network: the loop runs locally and rests the robot when the link to the core is down, or
when nothing (intent or audio) has been heard from it for `watchdog_s`, so a frozen core cannot leave the head
mid-gesture.

How far it turns to people (`pose.Stance`) follows what occupies it (`Body.engaged`) and the attention of a wake
(`Body.attention`). Woken, it glances: the head barely lifts, the antennas rise and it plays its wake sound; a quick
request done, it nods and goes back to sleep as the core puts it to sleep. When the exchange goes on (a conversation),
or anything else occupies it (a call, a person watching, a picture being taken, a tool running), the head comes up
and follows the person. It shows what became of a turn without a word (`acknowledge`): heard and at work, it tilts
its head and lifts its antennas (not over a gesture still under way: it may come again while the answer is slow); a
quick action done, it nods; no answer, it shakes its head. While its voice plays, the head sways with its loudness
(`played`, from the speaker).

The assistant moves it too, through its tools (`tools.py`): `show` a gesture or an expression, which returns
once it has been shown, after the head has risen when it has to. Each is a target like any other, through `SafeRobot`.
While the core waits for that result it may stay silent: a move it asked for counts as hearing from it, so the
watchdog does not cut it (a move lasts seconds, and the tool's own timeout bounds the wait); a lost link still rests
the robot at once, and the move fails, as it does when another move takes its place. A move with a sound of its own
(Pollen's recordings) plays it, unless the voice is speaking.

The motors follow the safety policy of `SafeRobot`: a soft start before the first gesture (P2), a soft stop when
closed (P3), nothing more once halted (P4). Asleep or held at rest for `sleep_after_s`, it lies down and turns its
motors off (P5). A glance then turns on the antennas alone: they rise at once, the head stays lying, and the 2 s or so
of raising it are spent only when the conversation goes on (or anything else needs the head).

Awake to the conversation, with `ears` (the microphone array), it attends to the person who woke it (`gaze.py`): the
head turns to them, then onto their face with `eyes`, never toward another voice; the array listens toward them
(`Ears.focus`) until it sleeps. The senses are read only while awake and linked, `HEAR_HZ` and `LOOK_HZ` times a
second; otherwise the head looks ahead and the array listens all around. While it speaks, its own voice comes from its
own speaker: the voice is not followed then, faces still are.
"""

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

from nestor_satellite import Attention, Behavior, Body, Expression, Meaning, Use

from nestor_reachy.gaze import AHEAD, Ears, Eyes, Gaze
from nestor_reachy.motion import Follower, Loudness
from nestor_reachy.pose import (
    ASLEEP,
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
    Sound,
    Stance,
    Vocabulary,
    attitude,
    base,
    sway,
)
from nestor_reachy.robot import STALL_S, SafeRobot

logger = logging.getLogger(__name__)

HEAR_HZ = 10  # direction of arrival readings per second, while awake
LOOK_HZ = 4  # face detections per second, while awake
FOCUS_DEAD_ZONE_DEG = 8.0  # the array listens toward the person again once they are this far from where it did

type Shown = Gesture | Expression
type Cue = Callable[[bytes, int], None]  # plays a short sound of its own (`Satellite.cue`)

ACKNOWLEDGED = {Meaning.HEARD: Gesture.TILT, Meaning.DONE: Gesture.NOD, Meaning.FAILED: Gesture.SHAKE}


@dataclass(slots=True)
class _Move:
    """A gesture or an expression, from `at`. A `held` one is the robot's own (asked by the assistant, or
    an acknowledgement): it waits for the head to rise. The core's expressions go with its words: never held."""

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
        vocabulary: Vocabulary | None = None,
        cue: Cue | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._robot = robot
        self._ears, self._eyes = ears, eyes
        self._vocabulary = vocabulary or Vocabulary()
        self._cue = cue
        self._gaze = Gaze()
        self._follower = Follower(REST)
        self._loudness = Loudness()
        self._watchdog_s = watchdog_s
        self._sleep_after_s = sleep_after_s
        self._dormant_since: float | None = None
        self._clock = clock
        self._behavior = Behavior.IDLE
        self._uses: frozenset[Use] = frozenset()
        self._attention: Attention | None = None
        self._moves: dict[type[Shown], _Move] = {}  # the latest gesture and expression
        self._showing = 0  # moves asked by the assistant, still being shown
        self._heard_at: float | None = None
        self._identify_at: float | None = None
        self._framed_at: float | None = None
        self._head = (0.0, 0.0)  # where the head looks (yaw, pitch): where it was last sent, or lying
        self._sounding_until = 0.0  # its own sound plays from its speaker until then
        self._focused: float | None = None  # the direction the array listens toward, from the head
        self._linked = False
        self._loops: list[asyncio.Task[None]] = []
        self._closed = False
        self.lost = False

    # Intents, from the network loop: they only update the state.

    def behavior(self, behavior: Behavior) -> None:
        self._behavior = behavior

    def expression(self, expression: Expression, intensity: float) -> None:
        self._begin(expression, held=False)

    def engaged(self, uses: frozenset[Use]) -> None:
        if Use.VOICE not in uses:
            self._attention = None  # sleep ends the attention of a wake
        self._uses = uses
        if Use.VOICE not in uses and self._behavior in (Behavior.LISTENING, Behavior.THINKING):
            self._behavior = Behavior.IDLE  # they end with the microphone; its voice goes on speaking

    def attention(self, attention: Attention) -> None:
        self._attention = attention
        if attention is Attention.GLANCE:  # a wake: the person who woke it is placed anew
            self._gaze.reset(self._clock())
            self._play(self._vocabulary.wake)

    def acknowledge(self, meaning: Meaning) -> None:
        if meaning is Meaning.HEARD and self._gesturing(self._clock()):
            return  # still at work: no tilt over a gesture already shown
        self._begin(ACKNOWLEDGED[meaning], held=True)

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
        """How far it turns to people: up while a conversation or anything but the voice occupies it, a glance when
        just woken, asleep otherwise."""
        if self._uses - {Use.VOICE} or (Use.VOICE in self._uses and self._attention is Attention.CONVERSATION):
            return FULL
        return GLANCE if Use.VOICE in self._uses else ASLEEP

    async def show(self, shown: Shown) -> None:
        """The assistant's own move: a gesture or an expression, from now; returns once it has been shown on
        the robot (later when the head first has to rise). Raises `RuntimeError` when it is not shown to its end: the
        motors are off (an emergency stop, a lost robot, the driver stopping), the link to the core is lost, or another
        move took its place."""
        move = self._begin(shown, held=True)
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
        lying = self._robot.perked  # the head's motors off: it lies where it lay down
        self._head = (SLEEP.yaw, SLEEP.pitch) if lying else (current.yaw, current.pitch)
        return current

    def _begin(self, shown: Shown, *, held: bool) -> _Move:
        clip = GESTURES[shown] if isinstance(shown, Gesture) else self._vocabulary.expressions[shown]
        move = self._moves[type(shown)] = _Move(clip, self._clock(), held)
        if self._behavior is not Behavior.SPEAKING:  # never over its voice
            self._play(clip.sound)
        return move

    def _play(self, sound: Sound | None) -> None:
        if sound is not None and self._cue is not None:
            self._cue(sound.pcm, sound.rate)
            self._sounding_until = self._clock() + len(sound.pcm) / 2 / sound.rate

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

    def _antennas_do(self) -> bool:
        """The antennas alone can show what it is asked: a glance, or identifying itself."""
        return self.stance is GLANCE or self._identifying(self._clock())

    def _needs_head(self) -> bool:
        """The head must be up: more than a glance, a move the assistant asked, or the voice speaking to it asleep
        (unless a glance already raised the antennas: the answer to a quick request ends as it began)."""
        stance = self.stance
        speaking_asleep = stance is ASLEEP and self._behavior is not Behavior.IDLE and not self._robot.perked
        return stance is FULL or bool(self._showing) or speaking_asleep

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
                needs_head = self._needs_head()
                if self.dormant():
                    await robot.rest()
                elif robot.holding or (robot.perked and not needs_head):
                    await robot.set_target(self.target())
                elif not robot.perked and self._antennas_do() and not needs_head:
                    await robot.perk()  # P5: a glance after a long sleep, or identifying itself: the antennas alone
                else:  # P2, P5: the head rises first, the gestures wait for it
                    began = self._clock()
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
        """Awake, where the person's voice comes from (not while it speaks itself), and the array listening toward
        them; asleep, all around."""
        while not self.lost:
            await asyncio.sleep(1 / HEAR_HZ)
            if not self.awake:
                if self._focused is not None:
                    self._focused = None
                    await ears.unfocus()
                continue
            if self._behavior is not Behavior.SPEAKING and self._clock() >= self._sounding_until:  # not its own
                direction = await ears.voice()
                if direction is not None and self.awake:
                    self._gaze.heard(direction, self._head, self._clock())
            person = self._gaze.person
            if person is not None and self.awake:
                toward = person[0] - self._head[0]
                if self._focused is None or abs(toward - self._focused) > FOCUS_DEAD_ZONE_DEG:
                    self._focused = toward
                    await ears.focus(toward)

    async def _look(self, eyes: Eyes) -> None:
        """Awake, the faces in sight, once the person who woke it is placed."""
        while not self.lost:
            await asyncio.sleep(1 / LOOK_HZ)
            if self.awake and self._gaze.person is not None:
                faces = await eyes.faces()
                if self.awake:
                    self._gaze.saw(faces, self._head)

    def _postpone(self, by: float) -> None:
        """What the robot was asked to show while the head rose is shown once it is up, from its start; the core's
        expressions went with its words, and are not held back."""
        if self._identify_at is not None:
            self._identify_at += by
        for move in self._moves.values():
            if move.held:
                move.at += by
