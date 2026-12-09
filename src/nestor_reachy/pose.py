"""Reachy Mini's body language: where the head and antennas are at time `t`, as a pure function.

Idle, whether anything occupies the device shows (the conversation, a call, a person watching, a picture, a tool): at
rest, the head is lowered and the antennas hang still; engaged, the head is up and the antennas raised. Becoming
engaged, whatever the attitude, the antennas flick up over `PERK_S`. Each attitude has its own motion (leaning in to
listen, a wandering gaze while thinking, a sway while speaking), engaged or not, around the direction it looks at
(`gaze`: toward who speaks, see `gaze.py`); a speech beat is a short nod; an expression rises then fades back over
`EXPRESSION_S`; a gesture (a nod, a shake of the head) lasts its own `duration`; a glance turns the head toward a
`Direction` for `GLANCE_S`, in place of the gaze; identifying itself, it wiggles its antennas for `IDENTIFY_S`.
Every pose is clamped to `LIMITS`. A gesture or a glance turns the head no faster than `MOVE_DEG_S`, so that with
the attitude's own motion, whatever the gaze holds, it is drawn slower than `SPEEDS`.
"""

import math
from dataclasses import dataclass, replace
from enum import StrEnum

from nestor_satellite import Behavior, Expression

RATE_HZ = 30
EXPRESSION_S = 1.6  # how long an expression lasts before the attitude takes over again
BEAT_S = 0.25  # how long a speech accent lasts
IDENTIFY_S = 2.0  # how long it wiggles its antennas when asked to make itself noticed
PERK_S = 0.4  # how long its antennas flick up when it wakes
GLANCE_S = 3.0  # how long it looks toward a direction before its gaze takes over again
GLANCE_EASE_S = 0.4  # the shortest time its head takes to turn toward the direction, and back
MOVE_DEG_S = 45.0  # the fastest a gesture or a glance turns the head: the attitudes sway under 12 deg/s on top
REST_ANTENNAS = (-0.17, 0.17)  # rad, [right, left]


class Gesture(StrEnum):
    """A movement of the head that means something on its own."""

    NOD = "nod"  # yes, or done: the head dips twice
    SHAKE = "shake"  # no: the head turns from side to side

    @property
    def duration(self) -> float:
        return _GESTURES[self][2] / _GESTURES[self][1]


# Per gesture: its amplitude (degrees), frequency (Hz) and number of cycles. Peak speed, 2 pi amplitude frequency for
# a shake and pi amplitude frequency for a nod, stays under `MOVE_DEG_S`: about 44 deg/s.
_GESTURES = {Gesture.NOD: (7.0, 2.0, 2), Gesture.SHAKE: (7.0, 1.0, 2)}


class Direction(StrEnum):
    """Where it can look, from its own point of view: its left is the viewer's right."""

    AHEAD = "ahead"
    LEFT = "left"
    RIGHT = "right"
    UP = "up"
    DOWN = "down"

    @property
    def gaze(self) -> tuple[float, float]:
        """(yaw, pitch) in degrees: yaw positive to its left, pitch positive down."""
        return _DIRECTIONS[self]


_DIRECTIONS = {Direction.AHEAD: (0.0, 0.0), Direction.LEFT: (18.0, 0.0), Direction.RIGHT: (-18.0, 0.0),
               Direction.UP: (0.0, -12.0), Direction.DOWN: (0.0, 12.0)}  # fmt: skip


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
    yaw: float = 0.0  # degrees
    z: float = 0.0  # mm
    antennas: tuple[float, float] = REST_ANTENNAS  # rad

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


REST = Pose()
# The SDK's sleep pose (`SLEEP_HEAD_POSE`, `SLEEP_ANTENNAS_JOINT_POSITIONS`) as far as a `Pose` says it: the head laid
# on the body (and 21 mm back), antennas folded down. Outside `LIMITS`: only the SDK's own `goto` reaches it.
SLEEP = Pose(pitch=24.4, z=-44, antennas=(-3.05, 3.05))


@dataclass(frozen=True, slots=True)
class Speeds:
    """The fastest a target may move, per axis (P1). The SDK's own quickest gesture turns the head 20° in 0.2 s
    (100°/s on average): these stay under it. Woken with its motors on, the head comes up in about 0.3 s."""

    angle_deg_s: float = 60.0  # roll, pitch, yaw
    z_mm_s: float = 30.0
    antenna_rad_s: float = 4.0


SPEEDS = Speeds()


def toward(current: Pose, target: Pose, dt: float, speeds: Speeds = SPEEDS) -> Pose:
    """The pose `dt` seconds on from `current`, moving to `target` in a straight line, no axis faster than `speeds`."""

    def step(now: float, wanted: float, speed: float) -> float:
        reach = max(dt, 0.0) * speed
        return wanted if abs(wanted - now) <= reach else now + math.copysign(reach, wanted - now)

    roll, pitch, yaw, z, right, left = map(step, _axes(current), _axes(target), _per_axis(speeds))
    return Pose(roll, pitch, yaw, z, (right, left))


def travel_s(start: Pose, end: Pose, speeds: Speeds = SPEEDS) -> float:
    """How long going from `start` to `end` takes when no axis moves faster than `speeds`."""
    return max(abs(b - a) / speed for a, b, speed in zip(_axes(start), _axes(end), _per_axis(speeds), strict=True))


def _axes(pose: Pose) -> tuple[float, ...]:
    return (pose.roll, pose.pitch, pose.yaw, pose.z, *pose.antennas)


def _per_axis(speeds: Speeds) -> tuple[float, ...]:
    angle, z, antenna = speeds.angle_deg_s, speeds.z_mm_s, speeds.antenna_rad_s
    return (angle, angle, angle, z, antenna, antenna)


def pose(
    behavior: Behavior,
    t: float,
    *,
    engaged: bool = False,  # a welcomed device is asleep and does nothing (W1)
    engaged_age: float | None = None,
    expression: Expression | None = None,
    expression_age: float = 0.0,
    beat_age: float | None = None,
    gesture: Gesture | None = None,
    gesture_age: float = 0.0,
    glance: Direction | None = None,
    glance_age: float = 0.0,
    gaze: tuple[float, float] = (0.0, 0.0),
) -> Pose:
    """The pose at `t`; `gaze` (yaw, pitch, degrees) turns the whole of it, or `glance` while it lasts, then it is
    clamped to `LIMITS`."""
    breath = math.sin(2 * math.pi * 0.25 * t)
    if behavior is Behavior.LISTENING:
        current = Pose(roll=4, pitch=-5, z=2 + breath, antennas=(-0.4, 0.4))
    elif behavior is Behavior.THINKING:
        current = Pose(roll=8, pitch=-3, yaw=6 * math.sin(2 * math.pi * 0.3 * t), antennas=(-0.6, 0.1))
    elif behavior is Behavior.SPEAKING:
        sway = math.sin(2 * math.pi * 0.6 * t)
        current = Pose(roll=2 * sway, yaw=3 * sway, z=1, antennas=(-0.25 - 0.08 * sway, 0.25 - 0.08 * sway))
    elif not engaged:
        current = Pose(pitch=12, z=-4 + 0.5 * math.sin(2 * math.pi * 0.15 * t), antennas=(0.4, -0.4))
    else:
        current = Pose(pitch=-4, z=3 + 1.5 * breath, antennas=(-0.5 - 0.03 * breath, 0.5 + 0.03 * breath))

    if engaged_age is not None and 0 <= engaged_age < PERK_S:  # just engaged: the antennas flick up, whatever
        perk = 0.4 * math.sin(math.pi * engaged_age / PERK_S)
        current = replace(current, antennas=(current.antennas[0] - perk, current.antennas[1] + perk))

    if beat_age is not None and beat_age < BEAT_S:
        nod = math.sin(math.pi * beat_age / BEAT_S)
        current = replace(current, pitch=current.pitch + 4 * nod)

    if expression is not None and expression_age < EXPRESSION_S:
        weight = math.sin(math.pi * expression_age / EXPRESSION_S)  # rises, then fades back
        current = _blend(current, _expression(expression, expression_age), weight)

    if gesture is not None and 0 <= gesture_age < gesture.duration:
        amplitude, frequency, _ = _GESTURES[gesture]
        phase = 2 * math.pi * frequency * gesture_age
        if gesture is Gesture.NOD:
            current = replace(current, pitch=current.pitch + amplitude * (1 - math.cos(phase)) / 2)
        else:
            current = replace(current, yaw=current.yaw + amplitude * math.sin(phase))

    if glance is not None and 0 <= glance_age < GLANCE_S:
        way = max(abs(glance.gaze[0] - gaze[0]), abs(glance.gaze[1] - gaze[1]))
        ease = max(GLANCE_EASE_S, way / MOVE_DEG_S)  # the longer the way, the longer the turn
        weight = min(1.0, glance_age / ease, (GLANCE_S - glance_age) / ease)
        gaze = (gaze[0] + (glance.gaze[0] - gaze[0]) * weight, gaze[1] + (glance.gaze[1] - gaze[1]) * weight)
    return replace(current, yaw=current.yaw + gaze[0], pitch=current.pitch + gaze[1]).clamped()


def identify(current: Pose, age: float) -> Pose:
    """The antennas wiggling fast and wide over `current` for `IDENTIFY_S`, then `current` again. Only
    the antennas move: it is safe even while the head rests, and readable from across the room."""
    if not 0 <= age < IDENTIFY_S:
        return current
    swing = 0.6 * math.sin(2 * math.pi * 3 * age)
    return replace(current, antennas=(current.antennas[0] - swing, current.antennas[1] + swing)).clamped()


def _expression(expression: Expression, age: float) -> Pose:
    fast = math.sin(2 * math.pi * 6 * age)
    match expression:
        case Expression.JOY:
            return Pose(roll=6 * fast, pitch=-6, z=6, antennas=(-0.8 + 0.3 * fast, 0.8 + 0.3 * fast))
        case Expression.SIGH:
            return Pose(pitch=10, z=-5, antennas=(0.4, -0.4))
        case Expression.THOUGHTFUL:
            return Pose(roll=12, yaw=10, pitch=-4, antennas=(-0.7, 0.0))
        case Expression.WHISPER:
            return Pose(pitch=6, yaw=-8, z=-3, antennas=(-0.05, 0.05))
        case Expression.EXCITED:
            return Pose(pitch=-8, z=7, antennas=(-0.9 + 0.4 * fast, 0.9 - 0.4 * fast))
        case _:  # Expression.AHEM, clearing the throat
            return Pose(pitch=6 * abs(fast), antennas=REST_ANTENNAS)


def _blend(a: Pose, b: Pose, weight: float) -> Pose:
    def mix(x: float, y: float) -> float:
        return x + (y - x) * weight

    return Pose(
        mix(a.roll, b.roll),
        mix(a.pitch, b.pitch),
        mix(a.yaw, b.yaw),
        mix(a.z, b.z),
        (mix(a.antennas[0], b.antennas[0]), mix(a.antennas[1], b.antennas[1])),
    )
