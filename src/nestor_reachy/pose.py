"""Reachy Mini's body language as pure functions and data: no I/O, no clock.

A target is three layers added together, then clamped to `LIMITS`:

- the **stance** (`Stance`): how far the robot turns to people. Asleep, the head is lowered and the antennas hang
  (`REST`); at a glance, the head barely lifts and the antennas rise; in a conversation, the head is up. On it, the
  attitude (`attitude`: breathing, leaning in to listen, a wandering gaze while thinking) and the gaze toward the
  person. The animator smooths this layer (`motion.Follower`), no faster than `SLOW`;
- a **move** (`Clip`): a gesture (a tilt, a nod, a shake of the head), an expression, or a wiggle of the antennas to
  identify itself, as offsets from zero back to zero, no faster than `MOVES`. The built-in ones are keyframes joined
  in minimum jerk, timed from `MOVES` (`keyframes`); a recording of Pollen's emotions library replaces an expression
  when it fits (`fitted`);
- the **speech sway** (`sway`): small head motion that follows the loudness of the voice being played, no faster
  than `SWAY`.

`SLOW`, `MOVES` and `SWAY` add up to `SPEEDS`, the speed `SafeRobot` never lets a target exceed: no layer relies on
it to be slowed down.
"""

import itertools
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from nestor_satellite import Behavior, Expression

RATE_HZ = 30
CLIP_HZ = 50  # samples per second of a move
MIN_JERK_PEAK = 1.875  # a minimum jerk move's peak speed, over its average one


class Gesture(StrEnum):
    """A movement of the head that means something on its own."""

    TILT = "tilt"  # heard, at work on it: the head tilts to one side and back, the antennas lift
    NOD = "nod"  # yes, or done: the head dips twice
    SHAKE = "shake"  # no, or no answer: the head turns from side to side


@dataclass(frozen=True, slots=True)
class Limits:
    """The widest target ever sent to the motors."""

    angle_deg: float = 20.0  # roll, pitch, yaw
    z_mm: float = 10.0
    antenna_rad: float = 1.0


LIMITS = Limits()


@dataclass(frozen=True, slots=True)
class Pose:
    roll: float = 0.0  # degrees
    pitch: float = 0.0  # degrees, positive: head down
    yaw: float = 0.0  # degrees, positive: to its left
    z: float = 0.0  # mm
    antennas: tuple[float, float] = (0.0, 0.0)  # rad, [right, left]; raised: right negative, left positive

    def __add__(self, other: "Pose") -> "Pose":
        return Pose(*(a + b for a, b in zip(axes(self)[:4], axes(other)[:4], strict=True)),
                    (self.antennas[0] + other.antennas[0], self.antennas[1] + other.antennas[1]))  # fmt: skip

    def scaled(self, head: float, antennas: float | None = None) -> "Pose":
        """Each head axis times `head`, the antennas times `antennas` (`head` by default)."""
        a = head if antennas is None else antennas
        return Pose(self.roll * head, self.pitch * head, self.yaw * head, self.z * head,
                    (self.antennas[0] * a, self.antennas[1] * a))  # fmt: skip

    def clamped(self, limits: Limits = LIMITS) -> "Pose":
        def clamp(value: float, limit: float) -> float:
            return max(-limit, min(limit, value)) if math.isfinite(value) else 0.0

        angle, z, antenna = limits.angle_deg, limits.z_mm, limits.antenna_rad
        return Pose(
            clamp(self.roll, angle),
            clamp(self.pitch, angle),
            clamp(self.yaw, angle),
            clamp(self.z, z),
            (clamp(self.antennas[0], antenna), clamp(self.antennas[1], antenna)),
        )


ZERO = Pose()
# At rest: the head lowered, the antennas hanging. The watchdog's pose, and the one the head rises to first (P2).
REST = Pose(pitch=14, z=-4, antennas=(0.4, -0.4))
UP = Pose(pitch=-4, z=3, antennas=(-0.5, 0.5))  # the head up to someone, the antennas raised
# The SDK's sleep pose (`SLEEP_HEAD_POSE`, `SLEEP_ANTENNAS_JOINT_POSITIONS`) as far as a `Pose` says it: the head laid
# on the body (and 21 mm back), antennas folded down. Outside `LIMITS`: only the SDK's own `goto` reaches it.
SLEEP = Pose(pitch=24.4, z=-44, antennas=(-3.05, 3.05))


@dataclass(frozen=True, slots=True)
class Speeds:
    """How fast a target may move, per axis."""

    angle_deg_s: float = 60.0  # roll, pitch, yaw
    z_mm_s: float = 30.0
    antenna_rad_s: float = 4.0


# P1: the fastest any target moves. The SDK's own quickest gesture turns the head 20° in 0.2 s (100°/s on average):
# these stay under it.
SPEEDS = Speeds()
SLOW = Speeds(18.0, 10.0, 2.0)  # the stance, the attitude and the gaze, smoothed
MOVES = Speeds(27.0, 12.0, 1.6)  # a gesture, an expression, identifying itself
SWAY = Speeds(15.0, 8.0, 0.4)  # the head following the voice it plays


def toward(current: Pose, target: Pose, dt: float, speeds: Speeds = SPEEDS) -> Pose:
    """The pose `dt` seconds on from `current`, moving to `target` in a straight line, no axis faster than `speeds`."""

    def step(now: float, wanted: float, speed: float) -> float:
        reach = max(dt, 0.0) * speed
        return wanted if abs(wanted - now) <= reach else now + math.copysign(reach, wanted - now)

    roll, pitch, yaw, z, right, left = map(step, axes(current), axes(target), _per_axis(speeds))
    return Pose(roll, pitch, yaw, z, (right, left))


def travel_s(start: Pose, end: Pose, speeds: Speeds = SPEEDS) -> float:
    """How long going from `start` to `end` takes when no axis moves faster than `speeds`."""
    return max(abs(b - a) / speed for a, b, speed in zip(axes(start), axes(end), _per_axis(speeds), strict=True))


def axes(pose: Pose) -> tuple[float, ...]:
    """roll, pitch, yaw, z, right antenna, left antenna."""
    return (pose.roll, pose.pitch, pose.yaw, pose.z, *pose.antennas)


def _per_axis(speeds: Speeds) -> tuple[float, ...]:
    angle, z, antenna = speeds.angle_deg_s, speeds.z_mm_s, speeds.antenna_rad_s
    return (angle, angle, angle, z, antenna, antenna)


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
    lift = UP + REST.scaled(-1.0)
    return REST + lift.scaled(stance.head, stance.antennas)


def attitude(behavior: Behavior, t: float, stance: Stance) -> Pose:
    """The attitude's motion over the stance, at `t`: slow (under `SLOW`), and of the head only as far as it rose;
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
    return breath + offset.scaled(stance.head, stance.antennas)


def sway(loudness: float, t: float) -> Pose:
    """The head following the voice it plays: `loudness` from 0 (silence) to 1, changing no faster than
    `LOUDNESS_RATE` per second; each axis an oscillator of its own, under `SWAY` whatever the loudness does."""
    return Pose(
        roll=_SWAY_ROLL * loudness * math.sin(2 * math.pi * 1.3 * t + 0.4),
        pitch=_SWAY_PITCH * loudness * math.sin(2 * math.pi * 1.1 * t),
        yaw=_SWAY_YAW * loudness * math.sin(2 * math.pi * 0.6 * t + 1.7),
        z=_SWAY_Z * loudness * math.sin(2 * math.pi * 0.5 * t + 2.9),
    )


LOUDNESS_RATE = 3.0  # per second: from silence to full voice in a third of a second
# Amplitudes such that amplitude x (2 pi f + LOUDNESS_RATE) stays under `SWAY`.
_SWAY_PITCH = 0.9 * SWAY.angle_deg_s / (2 * math.pi * 1.1 + LOUDNESS_RATE)
_SWAY_ROLL = 0.5 * SWAY.angle_deg_s / (2 * math.pi * 1.3 + LOUDNESS_RATE)
_SWAY_YAW = 0.9 * SWAY.angle_deg_s / (2 * math.pi * 0.6 + LOUDNESS_RATE)
_SWAY_Z = 0.9 * SWAY.z_mm_s / (2 * math.pi * 0.5 + LOUDNESS_RATE)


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
        if not 0 <= age < self.duration:
            return ZERO
        position = age * CLIP_HZ
        i = int(position)
        a, b, w = self.samples[i], self.samples[i + 1], position - i
        return a + (b + a.scaled(-1.0)).scaled(w)


def keyframes(*offsets: Pose, holds: Sequence[float] = ()) -> Clip:
    """A move through `offsets`, from zero and back to zero, each stretch in minimum jerk and timed so that no axis
    goes faster than `MOVES`; `holds[i]` seconds still on the i-th offset."""
    stops = [ZERO, *offsets, ZERO]
    samples = [ZERO]
    for i, (a, b) in enumerate(itertools.pairwise(stops)):
        samples += _ramp(a, b)
        if i < len(holds):
            samples += [b] * round(holds[i] * CLIP_HZ)
    return Clip(tuple(samples))


def _ramp(a: Pose, b: Pose) -> list[Pose]:
    """From `a` (left out) to `b` in minimum jerk, timed so that no axis goes faster than `MOVES`."""
    steps = max(2, math.ceil(MIN_JERK_PEAK * travel_s(a, b, MOVES) * CLIP_HZ))
    return [a + (b + a.scaled(-1.0)).scaled(_min_jerk(k / steps)) for k in range(1, steps + 1)]


def _min_jerk(s: float) -> float:
    return s * s * s * (10 - 15 * s + 6 * s * s)


IDENTIFY = keyframes(*(Pose(antennas=(-0.25 * side, 0.25 * side)) for side in (1, -1, 1, -1)))
IDENTIFY_S = IDENTIFY.duration

# Every gesture moves the antennas too: with the head's motors off (a glance after a long sleep), they alone show it.
GESTURES: dict[Gesture, Clip] = {
    Gesture.TILT: keyframes(Pose(roll=8, antennas=(-0.3, 0.3)), holds=[0.2]),
    Gesture.NOD: keyframes(*[Pose(pitch=6, antennas=(0.25, -0.25)), ZERO] * 2),
    Gesture.SHAKE: keyframes(*[Pose(yaw=5, antennas=(-0.2, -0.2)), Pose(yaw=-5, antennas=(0.2, 0.2))] * 2),
}

# The expressions drawn by hand; a recording of Pollen's that fits replaces one (`fitted`).
EXPRESSIONS: dict[Expression, Clip] = {
    Expression.JOY: keyframes(
        Pose(roll=4, pitch=-4, z=3, antennas=(-0.5, 0.5)),
        Pose(roll=-4, pitch=-4, z=3, antennas=(-0.6, 0.6)),
        Pose(roll=4, pitch=-4, z=3, antennas=(-0.5, 0.5)),
    ),
    Expression.SIGH: keyframes(Pose(pitch=8, z=-4, antennas=(0.4, -0.4)), holds=[0.5]),
    Expression.THOUGHTFUL: keyframes(Pose(roll=8, yaw=8, pitch=-4, antennas=(-0.5, 0.0)), holds=[0.8]),
    Expression.WHISPER: keyframes(Pose(pitch=5, yaw=-6, z=-3, antennas=(0.15, -0.15)), holds=[0.6]),
    Expression.EXCITED: keyframes(
        Pose(pitch=-6, z=5, antennas=(-0.6, 0.6)),
        Pose(pitch=-6, z=5, antennas=(-0.3, 0.9)),
        Pose(pitch=-6, z=5, antennas=(-0.9, 0.3)),
    ),
    Expression.AHEM: keyframes(Pose(pitch=4), ZERO, Pose(pitch=4)),
}

# A recording plays only when its head moves at least this much of its size once fitted: smaller, it would show
# nothing of what was recorded, and the move drawn by hand stays.
MIN_FIT = 0.5
FIT_REACH = Limits(angle_deg=15.0, z_mm=8.0, antenna_rad=0.8)  # how far a recording may take the head from its pose
SMOOTH_SAMPLES = 5  # a recording is averaged over this many samples (100 ms): the jitter of a hand-guided recording


def fitted(samples: Sequence[Pose], rate: float, sound: Sound | None = None) -> Clip | None:
    """A recorded move (`samples` taken `rate` times a second, absolute poses) as a `Clip`: offsets from its first pose,
    smoothed, resampled at `CLIP_HZ`, and scaled down until it stays within `FIT_REACH` and `MOVES`, the turns of the
    head as one (its shape kept), its height and the antennas apart; then back to zero in minimum jerk. `None` when
    the turns of the head would keep less than `MIN_FIT` of their size."""
    if len(samples) < 2:
        return None
    relative = [p + samples[0].scaled(-1.0) for p in samples]
    half = SMOOTH_SAMPLES // 2
    smooth = [_mean(relative[max(0, i - half) : i + half + 1]) for i in range(len(relative))]
    smooth = [p + smooth[0].scaled(-1.0) for p in smooth]  # from zero
    count = math.floor((len(smooth) - 1) / rate * CLIP_HZ) + 1
    resampled = [_sample(smooth, k * rate / CLIP_HZ) for k in range(count)]

    def fit(group: Sequence[int], reach: float, speed: float) -> float:
        values = [[axes(p)[i] for i in group] for p in resampled]
        widest = max(abs(v) for row in values for v in row)
        fastest = max(abs(b - a) * CLIP_HZ for r, s in itertools.pairwise(values) for a, b in zip(r, s, strict=True))
        return min(1.0, reach / widest if widest else 1.0, speed / fastest if fastest else 1.0)

    turns = fit((0, 1, 2), FIT_REACH.angle_deg, MOVES.angle_deg_s)
    if turns < MIN_FIT:
        return None
    height = fit((3,), FIT_REACH.z_mm, MOVES.z_mm_s)
    antennas = fit((4, 5), FIT_REACH.antenna_rad, MOVES.antenna_rad_s)
    scaled = [Pose(p.roll * turns, p.pitch * turns, p.yaw * turns, p.z * height,
                   (p.antennas[0] * antennas, p.antennas[1] * antennas)) for p in resampled]  # fmt: skip
    return Clip((*scaled, *_ramp(scaled[-1], ZERO)), sound)


def _mean(poses: Sequence[Pose]) -> Pose:
    total = ZERO
    for p in poses:
        total = total + p
    return total.scaled(1 / len(poses))


def _sample(poses: Sequence[Pose], position: float) -> Pose:
    i = min(int(position), len(poses) - 2)
    a, b, w = poses[i], poses[i + 1], position - i
    return a + (b + a.scaled(-1.0)).scaled(w)


def peak_speeds(poses: Iterable[Pose], dt: float) -> Speeds:
    """The fastest each kind of axis moved over `poses`, taken `dt` seconds apart."""
    angle = z = antenna = 0.0
    previous: Pose | None = None
    for p in poses:
        if previous is not None:
            d = [abs(b - a) / dt for a, b in zip(axes(previous), axes(p), strict=True)]
            angle, z, antenna = max(angle, *d[:3]), max(z, d[3]), max(antenna, *d[4:])
        previous = p
    return Speeds(angle, z, antenna)


def within(speeds: Speeds, limit: Speeds) -> bool:
    eps = 1e-6
    return (speeds.angle_deg_s <= limit.angle_deg_s + eps and speeds.z_mm_s <= limit.z_mm_s + eps
            and speeds.antenna_rad_s <= limit.antenna_rad_s + eps)  # fmt: skip


@dataclass(frozen=True, slots=True)
class Vocabulary:
    """The robot's moves and sounds: its expressions (Pollen's recordings where they fit), and its wake sound."""

    expressions: Mapping[Expression, Clip] = field(default_factory=lambda: dict(EXPRESSIONS))
    wake: Sound | None = None
