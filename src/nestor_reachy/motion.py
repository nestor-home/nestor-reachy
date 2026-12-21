"""What keeps the robot's motion smooth over time: the slow layer's follower and the voice's loudness. Each holds a
state and is moved on by the time given to it (no clock of its own, no I/O)."""

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from nestor_reachy.pose import LOUDNESS_RATE, SLOW, Pose, Speeds, axes

ACCELERATE_S = 0.25  # the slow layer reaches its full speed in this time, and stops in as much
SETTLE_S = 0.15  # near its goal, it closes 63 % of the gap in this time
SUBSTEP_S = 1 / 120
HEARD_AFTER_S = 0.1  # a sound written to the speaker is heard this much later (its buffer)
QUIET_DB, LOUD_DB = -46.0, -18.0  # the voice's loudness, from silence to full


class Follower:
    """Moves a pose toward its goal as a body moves: speeding up and slowing down smoothly (bounded acceleration), no
    axis faster than `speeds`, settling without overshoot. A goal that jumps (the head rising, the gaze turning to
    someone, an attitude changing) becomes a motion."""

    def __init__(self, at: Pose, speeds: Speeds = SLOW) -> None:
        self._caps = (*(speeds.angle_deg_s,) * 3, speeds.z_mm_s, *(speeds.antenna_rad_s,) * 2)
        self.reset(at)

    def reset(self, at: Pose) -> None:
        """At `at`, still."""
        self._x = list(axes(at))
        self._v = [0.0] * 6

    @property
    def at(self) -> Pose:
        return _pose(self._x)

    def step(self, goal: Pose, dt: float) -> Pose:
        """Where it is `dt` seconds on, heading for `goal`."""
        target = axes(goal)
        steps = max(1, math.ceil(max(dt, 0.0) / SUBSTEP_S))
        h = max(dt, 0.0) / steps
        for _ in range(steps):
            for i, cap in enumerate(self._caps):
                gap = target[i] - self._x[i]
                accel = cap / ACCELERATE_S
                wanted = math.copysign(min(cap, math.sqrt(2 * accel * abs(gap)) * 0.9, abs(gap) / SETTLE_S), gap)
                self._v[i] += max(-accel * h, min(accel * h, wanted - self._v[i]))
                self._x[i] += self._v[i] * h
        return self.at


@dataclass(slots=True)
class _Heard:
    start: float
    end: float
    loudness: float


class Loudness:
    """How loud the voice it plays is now, from 0 to 1, as it is heard from the speaker (written sounds are heard one
    after another, `HEARD_AFTER_S` after they are written); it changes no faster than `LOUDNESS_RATE`."""

    def __init__(self) -> None:
        self._heard: deque[_Heard] = deque()
        self._level = 0.0
        self._at: float | None = None

    def played(self, pcm: bytes, rate: int, now: float) -> None:
        start = max(now + HEARD_AFTER_S, self._heard[-1].end if self._heard else 0.0)
        self._heard.append(_Heard(start, start + len(pcm) / 2 / rate, loudness(pcm)))

    def at(self, now: float) -> float:
        while self._heard and self._heard[0].end <= now:
            self._heard.popleft()
        wanted = self._heard[0].loudness if self._heard and self._heard[0].start <= now else 0.0
        dt = 0.0 if self._at is None else max(0.0, now - self._at)
        self._at = now
        self._level += max(-LOUDNESS_RATE * dt, min(LOUDNESS_RATE * dt, wanted - self._level))
        return self._level


def loudness(pcm: bytes) -> float:
    """16-bit PCM's loudness, from 0 (`QUIET_DB` or under) to 1 (`LOUD_DB` or over)."""
    samples = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32) / 32768
    if samples.size == 0:
        return 0.0
    db = 20 * math.log10(math.sqrt(float(np.mean(samples * samples))) + 1e-9)
    return max(0.0, min(1.0, (db - QUIET_DB) / (LOUD_DB - QUIET_DB)))


def _pose(values: list[float]) -> Pose:
    return Pose(values[0], values[1], values[2], values[3], (values[4], values[5]))
