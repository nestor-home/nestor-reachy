"""Reachy Mini's body language as pure functions and data: no I/O, no clock.

A target is three layers added together, then clamped to `LIMITS`, the robot's range:

- the **stance** (`Stance`): how far the robot turns to people. Asleep, the head is lowered and the antennas hang
  (`REST`); at a glance, the head barely lifts and the antennas rise; in a conversation, the head is up. On it, the
  attitude (`attitude`: breathing, leaning in to listen, a wandering gaze while thinking) and the gaze toward the
  person. The animator smooths this layer (`motion.Follower`), turning to people at `FOLLOW_PACE`;
- a **move** (`Clip`): a gesture (a nod, a shake of the head), an expression, or a wiggle of the antennas to
  identify itself, as offsets from zero back to zero. The built-in ones are keyframes joined in minimum jerk, at
  `GESTURE_PACE` (`keyframes`); a recording of Pollen's emotions library replaces an expression when it stays
  within the robot's limits, played as recorded (`recorded`);
- the **speech sway** (`sway`): small head motion that follows the loudness of the voice being played.

The paces are a look, not a limit. The only ceiling is `CEILING`, what the motors can do: `SafeRobot` never sends a
target faster, and joins a jump (a move replacing another, a stalled frame) smoothly instead of sending it.
"""

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from nestor_satellite import Behavior, Expression

RATE_HZ = 30
CLIP_HZ = 50  # samples per second of a move
MIN_JERK_PEAK = 1.875  # a minimum jerk move's peak speed, over its average one


class Gesture(StrEnum):
    """A movement of the head that means something on its own."""

    NOD = "nod"  # yes: the head dips twice
    SHAKE = "shake"  # no: the head turns from side to side


@dataclass(frozen=True, slots=True)
class Limits:
    """The robot's range, axis by axis, absolute: no target goes beyond it. Its axes are coupled (the Stewart platform),
    so a pose within it may still be out of the head's reach as a whole: the robot says so (`Robot.reaches`)."""

    # Roll and pitch: Pollen's documented head limits (reachy_mini docs, "Safety Limits": [-40°, +40°]).
    tilt_deg: float = 40.0
    # Yaw: the documented largest difference between the head's yaw and the body's (65°); the body never turns.
    yaw_deg: float = 65.0
    # The head's position, which the SDK documents no limit for: the envelope of Pollen's recorded emotions
    # (reachy-mini-emotions-library: x and y within ±30 mm, z from -49 to +20 mm).
    shift_mm: float = 30.0  # x, y
    z_mm: tuple[float, float] = (-50.0, 20.0)
    # The antennas, raised (or folded back): the URDF's joint range, ±180°. Hanging forward: nothing documented tells
    # where they would touch the head, so the envelope of Pollen's recordings (0.8 rad).
    antenna_raised_rad: float = math.pi
    antenna_hanging_rad: float = 0.8


LIMITS = Limits()


@dataclass(frozen=True, slots=True)
class Pose:
    roll: float = 0.0  # degrees
    pitch: float = 0.0  # degrees, positive: head down
    yaw: float = 0.0  # degrees, positive: to its left
    z: float = 0.0  # mm
    antennas: tuple[float, float] = (0.0, 0.0)  # rad, [right, left]; raised: right negative, left positive
    x: float = 0.0  # mm, positive: forward
    y: float = 0.0  # mm, positive: to its left

    @classmethod
    def of(cls, values: Sequence[float]) -> "Pose":
        """The pose of `axes` values: roll, pitch, yaw, z, right antenna, left antenna, x, y."""
        return cls(values[0], values[1], values[2], values[3], (values[4], values[5]), values[6], values[7])

    def __add__(self, other: "Pose") -> "Pose":
        return Pose.of([a + b for a, b in zip(axes(self), axes(other), strict=True)])

    def __sub__(self, other: "Pose") -> "Pose":
        return Pose.of([a - b for a, b in zip(axes(self), axes(other), strict=True)])

    def scaled(self, turns: float, z: float | None = None, antennas: float | None = None) -> "Pose":
        """The turns of the head (roll, pitch, yaw) times `turns`, its position times `z` and the antennas times
        `antennas` (both `turns` by default)."""
        z = turns if z is None else z
        a = turns if antennas is None else antennas
        return Pose(self.roll * turns, self.pitch * turns, self.yaw * turns, self.z * z,
                    (self.antennas[0] * a, self.antennas[1] * a), self.x * z, self.y * z)  # fmt: skip

    def clamped(self, limits: Limits = LIMITS) -> "Pose":
        def clamp(value: float, low: float, high: float) -> float:
            return max(low, min(high, value)) if math.isfinite(value) else 0.0

        tilt, yaw, shift = limits.tilt_deg, limits.yaw_deg, limits.shift_mm
        raised, hanging = limits.antenna_raised_rad, limits.antenna_hanging_rad
        return Pose(
            clamp(self.roll, -tilt, tilt),
            clamp(self.pitch, -tilt, tilt),
            clamp(self.yaw, -yaw, yaw),
            clamp(self.z, *limits.z_mm),
            (clamp(self.antennas[0], -raised, hanging), clamp(self.antennas[1], -hanging, raised)),
            clamp(self.x, -shift, shift),
            clamp(self.y, -shift, shift),
        )


def axes(pose: Pose) -> tuple[float, ...]:
    """roll, pitch, yaw, z, right antenna, left antenna, x, y."""
    return (pose.roll, pose.pitch, pose.yaw, pose.z, *pose.antennas, pose.x, pose.y)


def lerp(a: Pose, b: Pose, w: float) -> Pose:
    """From `a` (0) to `b` (1), in a straight line."""
    return a + (b - a).scaled(w)


ZERO = Pose()
# At rest: the head lowered, the antennas hanging. The watchdog's pose, and the one the head rises to first (P2).
REST = Pose(pitch=14, z=-4, antennas=(0.4, -0.4))
UP = Pose(pitch=-4, z=3, antennas=(-0.5, 0.5))  # the head up to someone, the antennas raised
_LIFT = UP - REST
# The SDK's sleep pose (`SLEEP_HEAD_POSE`, `SLEEP_ANTENNAS_JOINT_POSITIONS`) as far as a `Pose` says it: the head laid
# on the body, 21 mm back, antennas folded down. Only the SDK's own `goto` takes the head there.
SLEEP = Pose(pitch=24.4, z=-44, antennas=(-3.05, 3.05), x=-21)


@dataclass(frozen=True, slots=True)
class Speeds:
    """How fast a target moves, per axis."""

    angle_deg_s: float  # roll, pitch, yaw
    mm_s: float  # x, y, z
    antenna_rad_s: float


# P1: what the motors can do, and the only ceiling. The antennas: an XL330-M077-T each, 383 rev/min without load at
# 5 V (Robotis e-manual), 40.1 rad/s. The head: six XL330-M288-T (103 rev/min at 5 V, 618°/s at the horn) through a
# Stewart platform, which gives no simple bound for the head itself; so the quickest of Pollen's recorded emotions
# (reachy-mini-emotions-library, 99th percentile of each recording's speed): `wake-mini-up` turns it at 611°/s,
# `reprimand1` moves it sideways at 347 mm/s.
CEILING = Speeds(611.0, 347.0, 40.1)
# The paces of its own motion, for how they look (not limits). Turning to people and changing stance: lively, as
# one turns to whoever speaks.
FOLLOW_PACE = Speeds(90.0, 60.0, 6.0)
# Its gestures: each stroke at the SDK's own gesture pace on average (its quickest turns the head 20° in 0.2 s), in
# minimum jerk, and never quicker than `STROKE_S`, below which a small stroke reads as a twitch.
GESTURE_PACE = Speeds(100.0, 60.0, 8.0)
STROKE_S = 0.15


def toward(current: Pose, target: Pose, dt: float, speeds: Speeds = CEILING) -> Pose:
    """The pose `dt` seconds on from `current`, moving to `target` in a straight line, no axis faster than `speeds`."""

    def step(now: float, wanted: float, speed: float) -> float:
        reach = max(dt, 0.0) * speed
        return wanted if abs(wanted - now) <= reach else now + math.copysign(reach, wanted - now)

    return Pose.of(list(map(step, axes(current), axes(target), per_axis(speeds))))


def travel_s(start: Pose, end: Pose, speeds: Speeds = CEILING) -> float:
    """How long going from `start` to `end` takes when no axis moves faster than `speeds`."""
    return max(abs(b - a) / speed for a, b, speed in zip(axes(start), axes(end), per_axis(speeds), strict=True))


def per_axis(speeds: Speeds) -> tuple[float, ...]:
    """`speeds` for each of `axes`."""
    angle, shift, antenna = speeds.angle_deg_s, speeds.mm_s, speeds.antenna_rad_s
    return (angle, angle, angle, shift, antenna, antenna, shift, shift)


@dataclass(frozen=True, slots=True)
class Stance:
    """How far the robot turns to people: the head's rise (0 lowered, 1 up) and the antennas' (0 hanging, 1 raised)."""

    head: float
    antennas: float


ASLEEP = Stance(0.0, 0.0)
GLANCE = Stance(0.3, 1.0)  # woke for one request: the head barely lifts, the antennas rise
FULL = Stance(1.0, 1.0)  # in a conversation, or anything else occupies it: the head up


def base(stance: Stance) -> Pose:
    """Where the stance holds the head and antennas, before the attitude."""
    return REST + _LIFT.scaled(stance.head, stance.head, stance.antennas)


def attitude(behavior: Behavior, t: float, stance: Stance) -> Pose:
    """The attitude's motion over the stance, at `t`: slow, and of the head only as far as it rose;
    asleep or not, it breathes."""
    breath = Pose(z=0.6 * math.sin(2 * math.pi * 0.25 * t))
    if behavior is Behavior.LISTENING:  # leaning in, the antennas open
        offset = Pose(roll=4, pitch=-2, z=1, antennas=(-0.1, 0.1))
    elif behavior is Behavior.THINKING:  # looking away, one antenna down
        offset = Pose(roll=7, pitch=-1, yaw=5 * math.sin(2 * math.pi * 0.15 * t), antennas=(-0.1, -0.4))
    elif behavior is Behavior.SPEAKING:  # its sway follows the voice (`sway`)
        offset = Pose(z=1)
    else:
        offset = ZERO
    return breath + offset.scaled(stance.head, stance.head, stance.antennas)


def sway(loudness: float, t: float) -> Pose:
    """The head following the voice it plays: `loudness` from 0 (silence) to 1, changing no faster than
    `LOUDNESS_RATE` per second; each axis an oscillator of its own."""
    return Pose(
        roll=_SWAY_ROLL * loudness * math.sin(2 * math.pi * 1.3 * t + 0.4),
        pitch=_SWAY_PITCH * loudness * math.sin(2 * math.pi * 1.1 * t),
        yaw=_SWAY_YAW * loudness * math.sin(2 * math.pi * 0.6 * t + 1.7),
        z=_SWAY_Z * loudness * math.sin(2 * math.pi * 0.5 * t + 2.9),
    )


LOUDNESS_RATE = 3.0  # per second: from silence to full voice in a third of a second
# How far the voice sways the head (degrees, mm).
_SWAY_PITCH = 1.4
_SWAY_ROLL = 0.7
_SWAY_YAW = 2.0
_SWAY_Z = 1.2


@dataclass(frozen=True, slots=True)
class Sound:
    """A short sound of the robot's own: 16-bit mono PCM at `rate`."""

    pcm: bytes
    rate: int


@dataclass(frozen=True, slots=True)
class Clip:
    """A move: offsets from the pose it plays over, sampled `CLIP_HZ` times a second and joined in straight lines,
    from zero back to zero; with its own sound, played as it starts."""

    samples: tuple[Pose, ...]
    sound: Sound | None = field(default=None, compare=False)

    @property
    def duration(self) -> float:
        return (len(self.samples) - 1) / CLIP_HZ

    def at(self, age: float) -> Pose:
        """The offsets `age` seconds in; zero before and after."""
        return _sample(self.samples, age * CLIP_HZ) if 0 <= age < self.duration else ZERO


def keyframes(*offsets: Pose, holds: Sequence[float] = (), stroke_s: float = STROKE_S) -> Clip:
    """A move through `offsets`, from zero and back to zero, each stroke in minimum jerk at `GESTURE_PACE` and in
    `stroke_s` at least (a slow move is slow by its look, not by a cap); `holds[i]` seconds still on the i-th offset."""
    stops = [ZERO, *offsets, ZERO]
    samples = [ZERO]
    for i, (a, b) in enumerate(itertools.pairwise(stops)):
        samples += _ramp(a, b, stroke_s)
        if i < len(holds):
            samples += [b] * round(holds[i] * CLIP_HZ)
    return Clip(tuple(samples))


def _ramp(a: Pose, b: Pose, stroke_s: float = STROKE_S) -> list[Pose]:
    """From `a` (left out) to `b` in minimum jerk, at `GESTURE_PACE` on average and in `stroke_s` at least."""
    steps = max(2, math.ceil(max(stroke_s, travel_s(a, b, GESTURE_PACE)) * CLIP_HZ))
    return [lerp(a, b, min_jerk(k / steps)) for k in range(1, steps + 1)]


def min_jerk(s: float) -> float:
    """From 0 to 1 as `s` goes from 0 to 1, starting and ending still."""
    return s * s * s * (10 - 15 * s + 6 * s * s)


IDENTIFY = keyframes(*(Pose(antennas=(-0.25 * side, 0.25 * side)) for side in (1, -1, 1, -1)))

# Every gesture moves the antennas too: with the head's motors off (a glance after a long sleep), they alone show it.
GESTURES: dict[Gesture, Clip] = {
    Gesture.NOD: keyframes(*[Pose(pitch=6, antennas=(0.25, -0.25)), ZERO] * 2),
    Gesture.SHAKE: keyframes(*[Pose(yaw=5, antennas=(-0.2, -0.2)), Pose(yaw=-5, antennas=(0.2, 0.2))] * 2),
}

# The expressions drawn by hand; a recording of Pollen's replaces one where chosen (`recorded`).
EXPRESSIONS: dict[Expression, Clip] = {
    Expression.JOY: keyframes(
        Pose(roll=4, pitch=-4, z=3, antennas=(-0.5, 0.5)),
        Pose(roll=-4, pitch=-4, z=3, antennas=(-0.6, 0.6)),
        Pose(roll=4, pitch=-4, z=3, antennas=(-0.5, 0.5)),
    ),
    Expression.SIGH: keyframes(Pose(pitch=8, z=-4, antennas=(0.4, -0.4)), holds=[0.5], stroke_s=0.7),
    Expression.THOUGHTFUL: keyframes(Pose(roll=8, yaw=8, pitch=-4, antennas=(-0.5, 0.0)), holds=[0.8], stroke_s=0.4),
    Expression.WHISPER: keyframes(Pose(pitch=5, yaw=-6, z=-3, antennas=(0.15, -0.15)), holds=[0.6], stroke_s=0.4),
    Expression.EXCITED: keyframes(
        Pose(pitch=-6, z=5, antennas=(-0.6, 0.6)),
        Pose(pitch=-6, z=5, antennas=(-0.3, 0.9)),
        Pose(pitch=-6, z=5, antennas=(-0.9, 0.3)),
    ),
    Expression.AHEM: keyframes(Pose(pitch=4), ZERO, Pose(pitch=4)),
}


def recorded(samples: Sequence[Pose], rate: float, sound: Sound | None = None, limits: Limits = LIMITS) -> Clip | None:
    """A recorded move (`samples` taken `rate` times a second, absolute poses) as a `Clip`, played as recorded: offsets
    from its first pose, resampled at `CLIP_HZ`, then back to zero in minimum jerk. `None` when a pose of it goes
    beyond `limits`: clamped, it would not be what was recorded."""
    if len(samples) < 2 or any(p != p.clamped(limits) for p in samples):
        return None
    relative = [p - samples[0] for p in samples]
    count = math.floor((len(relative) - 1) / rate * CLIP_HZ) + 1
    clip = [_sample(relative, k * rate / CLIP_HZ) for k in range(count)]
    return Clip((*clip, *_ramp(clip[-1], ZERO)), sound)


def _sample(poses: Sequence[Pose], position: float) -> Pose:
    """`poses` joined in straight lines, at `position` (in samples)."""
    i = min(int(position), len(poses) - 2)
    return lerp(poses[i], poses[i + 1], position - i)


@dataclass(frozen=True, slots=True)
class Vocabulary:
    """The robot's expressions: Pollen's recordings where chosen, with their sounds; drawn otherwise."""

    expressions: Mapping[Expression, Clip] = field(default_factory=lambda: EXPRESSIONS)
