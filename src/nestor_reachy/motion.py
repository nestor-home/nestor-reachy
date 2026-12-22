"""What keeps the robot's motion smooth over time: the slow layer's follower, the joints between targets that jump, and
the loudness of what its speaker plays. Each holds a state and is moved on by the time given to it (no clock of its own,
no I/O)."""

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from nestor_reachy.pose import (
    CEILING,
    FOLLOW_PACE,
    LOUDNESS_RATE,
    ZERO,
    Pose,
    axes,
    min_jerk,
    per_axis,
    toward,
)

ACCELERATE_S = 0.25  # the slow layer reaches its full speed in this time, and stops in as much
JOIN_S = 0.3  # a jump is joined over this time
# A target further than this from where its motion was heading is a jump (degrees for the head's turns, mm for its
# position, radians for the antennas; in the order of `axes`): at 30 frames a second, 19 of 20 of Pollen's recorded
# emotions stray less.
JUMP = (8.0, 8.0, 8.0, 6.0, 0.4, 0.4, 6.0, 6.0)
SETTLE_S = 0.15  # near its goal, it closes 63 % of the gap in this time
SUBSTEP_S = 1 / 120
HEARD_AFTER_S = 0.1  # what the speaker plays is heard this much later (its device's latency)
SPEAKER_HOLDS_S = 0.5  # the SDK's speaker holds no more than this (`Speaker`'s buffer), dropping the oldest
QUIET_DB, LOUD_DB = -46.0, -18.0  # the voice's loudness, from silence to full


class Follower:
    """Moves a pose toward its goal as a body moves: speeding up and slowing down smoothly (bounded acceleration), no
    axis faster than `FOLLOW_PACE`, settling without overshoot. A goal that jumps (the head rising, the gaze turning to
    someone, an attitude changing) becomes a motion."""

    _CAPS = per_axis(FOLLOW_PACE)
    _ACCELS = tuple(cap / ACCELERATE_S for cap in _CAPS)

    def __init__(self, at: Pose) -> None:
        self.reset(at)

    def reset(self, at: Pose) -> None:
        """At `at`, still."""
        self._x = list(axes(at))
        self._v = [0.0] * len(self._x)

    def step(self, goal: Pose, dt: float) -> Pose:
        """Where it is `dt` seconds on, heading for `goal`."""
        target = axes(goal)
        steps = max(1, math.ceil(max(dt, 0.0) / SUBSTEP_S))
        h = max(dt, 0.0) / steps
        for _ in range(steps):
            for i, (cap, accel) in enumerate(zip(self._CAPS, self._ACCELS, strict=True)):
                gap = target[i] - self._x[i]
                wanted = math.copysign(min(cap, math.sqrt(2 * accel * abs(gap)) * 0.9, abs(gap) / SETTLE_S), gap)
                self._v[i] += max(-accel * h, min(accel * h, wanted - self._v[i]))
                self._x[i] += self._v[i] * h
        return Pose.of(self._x)


class Joiner:
    """Targets as the motors get them. A target that goes on as its motion was heading passes as it is; one that jumps
    (one move replacing another, a frame late) is joined: the gap is taken up at once, then let go over `JOIN_S` in
    minimum jerk. Whatever comes, what is sent never moves faster than `CEILING` nor goes beyond `LIMITS`."""

    def __init__(self, at: Pose) -> None:
        self.sent = self._target = at  # what was last sent
        self._velocity = (0.0,) * len(JUMP)  # how the target was moving, per axis
        self._gap = ZERO  # the last jump, as it was then
        self._since = JOIN_S

    def step(self, target: Pose, dt: float) -> Pose:
        """What to send the motors `dt` seconds on, given `target`."""
        dt = max(dt, 0.0)
        was, now = axes(self._target), axes(target)
        heading = zip(was, now, self._velocity, JUMP, strict=True)
        if any(abs(b - (a + v * dt)) > jump for a, b, v, jump in heading):
            self._gap, self._since, self._velocity = self.sent - target, 0.0, (0.0,) * len(JUMP)
        else:
            self._since += dt
            self._velocity = tuple((b - a) / dt for a, b in zip(was, now, strict=True)) if dt else self._velocity
        self._target = target
        wanted = target + self._gap.scaled(1 - min_jerk(min(1.0, self._since / JOIN_S)))
        self.sent = toward(self.sent, wanted.clamped(), dt, CEILING)  # a gap taken up never passes `LIMITS`
        return self.sent


@dataclass(slots=True)
class _Piece:
    """A piece written to the speaker, played from `start` to `end`."""

    start: float
    end: float
    loudness: float


class Loudness:
    """How loud what the speaker plays is now, from 0 to 1, as it is heard; it changes no faster than `LOUDNESS_RATE`.

    It models the SDK's speaker: what is written plays after what it holds, and it holds no more than
    `SPEAKER_HOLDS_S`, dropping the oldest; what plays is heard `HEARD_AFTER_S` later."""

    def __init__(self) -> None:
        self._held: deque[_Piece] = deque()  # what the speaker holds, in the order it plays it
        self._level = 0.0
        self._at: float | None = None

    def played(self, pcm: bytes, rate: int, now: float) -> None:
        self._drop(now - HEARD_AFTER_S)
        start = max(now, self._held[-1].end) if self._held else now
        piece = _Piece(start, start + len(pcm) / 2 / rate, loudness(pcm))
        self._held.append(piece)
        if (over := piece.end - now - SPEAKER_HOLDS_S) > 0:  # the oldest is dropped: the rest plays sooner
            for held in self._held:  # what has not played yet moves `over` sooner, from now on
                if held.end > now:
                    held.start, held.end = max(min(held.start, now), held.start - over), max(now, held.end - over)
            self._drop(now - HEARD_AFTER_S)

    def sounding(self, now: float) -> bool:
        """A sound (not silence) is heard from the speaker now."""
        return self._heard(now) > 0.0

    def at(self, now: float) -> float:
        wanted = self._heard(now)
        dt = 0.0 if self._at is None else max(0.0, now - self._at)
        self._at = now
        self._level += max(-LOUDNESS_RATE * dt, min(LOUDNESS_RATE * dt, wanted - self._level))
        return self._level

    def _heard(self, now: float) -> float:
        """The loudness of what is heard now: what played `HEARD_AFTER_S` ago."""
        played = now - HEARD_AFTER_S
        self._drop(played)
        return self._held[0].loudness if self._held and self._held[0].start <= played else 0.0

    def _drop(self, now: float) -> None:
        while self._held and self._held[0].end <= now:
            self._held.popleft()


def loudness(pcm: bytes) -> float:
    """16-bit PCM's loudness, from 0 (`QUIET_DB` or under) to 1 (`LOUD_DB` or over)."""
    samples = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32)
    if samples.size == 0:
        return 0.0
    db = 20 * math.log10(math.sqrt(float(np.dot(samples, samples)) / samples.size) / 32768 + 1e-9)
    return max(0.0, min(1.0, (db - QUIET_DB) / (LOUD_DB - QUIET_DB)))
