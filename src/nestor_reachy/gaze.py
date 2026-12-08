"""Where the head looks while awake: toward the voice that speaks, then onto the face there.

The microphone array and the camera sit in the head, so both say where something is from where the head looks now:
a direction is added to the gaze the head holds. The voice comes first: once `SETTLE` readings agree within
`SPREAD_DEG` over `SETTLE_S`, the head turns toward them, unless they are within `VOICE_DEAD_ZONE_DEG` of the voice
it already turned to. Faces only refine that: the one closest to the voice, within `FACE_WINDOW_DEG` of it, takes the
gaze when it is more than `FACE_DEAD_ZONE_DEG` away. With no new reading the gaze holds; it reaches its target in an
exponential of `SMOOTH_S`, within `limits`, and `SafeRobot` bounds its speed as for any target.

`Ears` and `Eyes` are the ports to the senses; `Gaze` is pure (no I/O, the clock passed in).
"""

import math
from abc import ABC, abstractmethod
from collections import deque

from nestor_reachy.pose import LIMITS, Limits

SETTLE = 3  # voice readings that must agree before the head turns
SETTLE_S = 0.6  # how recent they must be
SPREAD_DEG = 15.0  # how far apart they may be
VOICE_DEAD_ZONE_DEG = 10.0  # a voice this close to the one looked at does not move the head
FACE_WINDOW_DEG = 25.0  # how far from the voice a face may be to be its speaker's
FACE_DEAD_ZONE_DEG = 3.0  # a face this close to the gaze does not move the head
SMOOTH_S = 0.5  # the gaze covers 63 % of the way to its target in this time

AHEAD = (0.0, 0.0)


class Ears(ABC):
    """Where a voice comes from, heard by the microphone array."""

    @abstractmethod
    async def voice(self) -> float | None:
        """The direction of the voice heard now, in degrees from where the head looks (positive: to its left), or
        `None` when no one speaks or the array cannot tell."""

    async def close(self) -> None:
        return None


class Eyes(ABC):
    """Where faces are, seen by the camera, found on the device: no image leaves it."""

    @abstractmethod
    async def faces(self) -> list[tuple[float, float]]:
        """The faces seen now, each as (yaw, pitch) in degrees from where the head looks (yaw positive: to its left;
        pitch positive: below)."""


class Gaze:
    """The (yaw, pitch) the head adds to its attitude, in degrees."""

    def __init__(self, limits: Limits = LIMITS) -> None:
        self._limit = limits.angle_deg
        self.reset()

    def reset(self) -> None:
        """Ahead again, at once, everything heard forgotten."""
        self._readings: deque[tuple[float, float]] = deque()
        self._voice: float | None = None  # the direction of the voice the head turned to
        self._target = self._at = AHEAD
        self._moved_at: float | None = None

    @property
    def listened(self) -> bool:
        """A voice gave the gaze a direction: faces can refine it."""
        return self._voice is not None

    def heard(self, direction: float, now: float) -> None:
        """A voice from `direction`, from where the head looks now."""
        self._readings.append((now, self._at[0] + direction))
        while self._readings and now - self._readings[0][0] > SETTLE_S:
            self._readings.popleft()
        recent = [yaw for _, yaw in self._readings]
        if len(recent) < SETTLE or max(recent) - min(recent) > SPREAD_DEG:
            return
        voice = sum(recent) / len(recent)
        if self._voice is None or abs(voice - self._voice) > VOICE_DEAD_ZONE_DEG:
            self._voice, self._target = voice, (self._clamp(voice), 0.0)

    def saw(self, faces: list[tuple[float, float]]) -> None:
        """Faces at these directions, from where the head looks now: the speaker's refines the gaze."""
        if self._voice is None:
            return
        voice = self._voice
        seen = [(self._at[0] + yaw, self._at[1] + pitch) for yaw, pitch in faces]
        near = [face for face in seen if abs(face[0] - voice) <= FACE_WINDOW_DEG]
        if not near:
            return
        yaw, pitch = min(near, key=lambda face: abs(face[0] - voice))
        if math.dist((yaw, pitch), self._target) > FACE_DEAD_ZONE_DEG:
            self._target = (self._clamp(yaw), self._clamp(pitch))

    def at(self, now: float) -> tuple[float, float]:
        """Where the gaze is at `now`, on its way to its target."""
        dt = 0.0 if self._moved_at is None else max(0.0, now - self._moved_at)
        self._moved_at = now
        weight = 1 - math.exp(-dt / SMOOTH_S)
        self._at = (
            self._at[0] + (self._target[0] - self._at[0]) * weight,
            self._at[1] + (self._target[1] - self._at[1]) * weight,
        )
        return self._at

    def _clamp(self, angle: float) -> float:
        return max(-self._limit, min(self._limit, angle))
