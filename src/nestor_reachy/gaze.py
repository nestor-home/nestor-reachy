"""Who the robot attends to while awake: the person who woke it, found by their voice, then by their face.

The microphone array and the camera sit in the head, so both say where something is from where the head looks now;
`Gaze` keeps directions from the body (the head's yaw and pitch added). The person is the voice heard as it wakes: the
first direction on which `SETTLE` readings agree within `SPREAD_DEG` over `SETTLE_S`, within `FIND_S` of the wake (the
word was just said, the request follows). From then on only that person is followed: a voice within `FOLLOW_DEG` of them
moves them (they walk), any other voice is not theirs (a television, someone else in the room) and turns nothing. Faces
refine the person: the one closest to them, within `FACE_WINDOW_DEG`, gives their direction, voice or not. Unknown,
nobody is followed and the head looks ahead. The gaze turns toward the person unless they are within a dead zone of
where it looks (`VOICE_DEAD_ZONE_DEG` for a voice, `FACE_DEAD_ZONE_DEG` for a face), within `GAZE_YAW_DEG` and
`GAZE_PITCH_DEG`; its height only once a face gives it. The animator smooths it like the rest of its attitude.

`Ears` and `Eyes` are the ports to the senses; `Gaze` is pure (no I/O, the clock passed in).
"""

import math
from abc import ABC, abstractmethod
from collections import deque

SETTLE = 3  # voice readings that must agree to place a voice
SETTLE_S = 0.6  # how recent they must be
SPREAD_DEG = 15.0  # how far apart they may be
FIND_S = 2.0  # the person who woke it is placed within this time of the wake, or not followed
FOLLOW_DEG = 30.0  # a voice this close to the person is theirs
FACE_WINDOW_DEG = 25.0  # how far from the person a face may be to be theirs
VOICE_DEAD_ZONE_DEG = 10.0  # a voice this close to the gaze does not move it (the array scatters)
FACE_DEAD_ZONE_DEG = 3.0  # nor a face this close
# How far the head turns to someone, from the body: well within the robot's range (yaw 65°, pitch 40°), leaving the
# attitude and the moves room on top, and as far as a head turns before the body would.
GAZE_YAW_DEG = 45.0
GAZE_PITCH_DEG = 25.0

AHEAD: tuple[float, float | None] = (0.0, None)  # (yaw, pitch); a pitch only once a face gives one


class Ears(ABC):
    """Where a voice comes from, heard by the microphone array; and, when it can, listening toward one direction."""

    @abstractmethod
    async def voice(self) -> float | None:
        """The direction of the voice heard now, in degrees from where the head looks (positive: to its left), or
        `None` when no one speaks or the array cannot tell."""

    async def focus(self, direction: float) -> None:
        """Listen toward `direction` (degrees from where the head looks, positive: left) rather than around: other
        voices are heard less. Without steerable beams, nothing changes."""
        return None

    async def unfocus(self) -> None:
        """Listen all around again."""
        return None

    async def close(self) -> None:
        return None


class Eyes(ABC):
    """Where faces are, seen by the camera, found on the device: no image leaves it."""

    @abstractmethod
    async def faces(self) -> list[tuple[float, float]]:
        """The faces seen now, each as (yaw, pitch) in degrees from where the head looks (yaw positive: to its left;
        pitch positive: below)."""


class Gaze:
    """The person attended to, and the (yaw, pitch) the gaze adds to the attitude, in degrees from the body."""

    def __init__(self) -> None:
        self.reset(-math.inf)

    def reset(self, woke: float) -> None:
        """Woken at `woke`: nobody placed yet, looking ahead."""
        self._woke = woke
        self._readings: deque[tuple[float, float]] = deque()
        self.person: tuple[float, float | None] | None = None  # (yaw, pitch) from the body; the pitch once a face says
        self.target: tuple[float, float | None] = AHEAD

    def heard(self, direction: float, head: tuple[float, float], now: float) -> None:
        """A voice from `direction`, from the head turned to `head` (yaw, pitch)."""
        self._readings.append((now, head[0] + direction))
        while self._readings and now - self._readings[0][0] > SETTLE_S:
            self._readings.popleft()
        recent = [yaw for _, yaw in self._readings]
        if len(recent) < SETTLE or max(recent) - min(recent) > SPREAD_DEG:
            return
        voice = sum(recent) / len(recent)
        if self.person is None:
            if now - self._woke <= FIND_S:
                self._place((voice, None), VOICE_DEAD_ZONE_DEG)
        elif abs(voice - self.person[0]) <= FOLLOW_DEG:
            self._place((voice, self.person[1]), VOICE_DEAD_ZONE_DEG)

    def saw(self, faces: list[tuple[float, float]], head: tuple[float, float]) -> None:
        """Faces at these directions, from the head turned to `head` (yaw, pitch): the person's places them, its pitch
        where the head should point to face them."""
        if self.person is None:
            return
        person = self.person
        seen = [(head[0] + yaw, head[1] + pitch) for yaw, pitch in faces]
        near = [face for face in seen if abs(face[0] - person[0]) <= FACE_WINDOW_DEG]
        if near:
            self._place(min(near, key=lambda face: abs(face[0] - person[0])), FACE_DEAD_ZONE_DEG)

    def _place(self, person: tuple[float, float | None], dead_zone: float) -> None:
        self.person = person
        aim = (_clamp(person[0], GAZE_YAW_DEG), None if person[1] is None else _clamp(person[1], GAZE_PITCH_DEG))
        known = (aim[1] is None) == (self.target[1] is None)
        if not known or math.dist((aim[0], aim[1] or 0.0), (self.target[0], self.target[1] or 0.0)) > dead_zone:
            self.target = aim


def _clamp(angle: float, limit: float) -> float:
    return max(-limit, min(limit, angle))
