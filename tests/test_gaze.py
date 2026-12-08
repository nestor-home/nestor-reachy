"""Awake, the head turns toward who speaks, then onto their face; calm, within its limits, and only while awake.

The senses are doubles placed in a room: a person stands at a direction from the robot's body, and the ears and the
eyes report it from where the head looks now (the head the robot was last sent to), as the array and the camera in
the head do. Time is real: the senses are read on the animator's own schedule.
"""

import asyncio
import random
from collections.abc import AsyncIterator, Callable

import pytest
from nestor_satellite import Behavior, Waking

from nestor_reachy import LIMITS, Animator, Ears, Eyes, SafeRobot

from .doubles import RecordingRobot, until


class Room:
    """Who speaks and where faces are, in degrees from the robot's body (yaw positive: left; pitch positive: below)."""

    def __init__(self, robot: RecordingRobot) -> None:
        self.robot = robot
        self.voice: float | None = None
        self.noise: Callable[[int], float] = lambda n: 0.0
        self.faces: list[tuple[float, float]] = []
        self.heard = 0  # how many times the array was read


class RoomEars(Ears):
    def __init__(self, room: Room) -> None:
        self.room = room

    async def voice(self) -> float | None:
        room = self.room
        room.heard += 1
        if room.voice is None:
            return None
        return room.voice + room.noise(room.heard) - room.robot.at.yaw


class RoomEyes(Eyes):
    def __init__(self, room: Room) -> None:
        self.room = room

    async def faces(self) -> list[tuple[float, float]]:
        at = self.room.robot.at
        return [(yaw - at.yaw, pitch - at.pitch) for yaw, pitch in self.room.faces]


@pytest.fixture
async def room() -> AsyncIterator[tuple[Animator, Room]]:
    """A linked animator, awake and listening, with ears and eyes in a room; closed after the test."""
    robot = RecordingRobot()
    room = Room(robot)
    animator = Animator(SafeRobot(robot), ears=RoomEars(room), eyes=RoomEyes(room))
    animator.connected(True)
    animator.waking(Waking.AWAKE)
    animator.behavior(Behavior.LISTENING)
    beating = asyncio.create_task(heartbeat(animator))
    await animator.start()
    yield animator, room
    beating.cancel()
    await animator.close()


async def heartbeat(animator: Animator) -> None:
    while True:
        animator.heartbeat()
        await asyncio.sleep(0.1)


async def settled(room: Room, yaw: float, pitch: float | None = None) -> None:
    async with asyncio.timeout(5):
        while not (abs(room.robot.at.yaw - yaw) < 1 and (pitch is None or abs(room.robot.at.pitch - pitch) < 1)):
            await asyncio.sleep(0.01)


async def held(room: Room, yaw: float, pitch: float | None = None) -> None:
    """The head stays there for a second."""
    async with asyncio.timeout(2):
        for _ in range(50):
            assert abs(room.robot.at.yaw - yaw) < 1 and (pitch is None or abs(room.robot.at.pitch - pitch) < 1)
            await asyncio.sleep(0.02)


async def test_the_head_turns_toward_the_voice_and_holds_when_it_stops(room: tuple[Animator, Room]) -> None:
    _, people = room
    people.voice = 15
    await settled(people, 15)
    people.voice = None
    await asyncio.sleep(1)
    assert abs(people.robot.at.yaw - 15) < 1, "still looking where the voice was"


async def test_then_it_settles_on_the_speakers_face_not_on_another(room: tuple[Animator, Room]) -> None:
    _, people = room
    people.faces = [(-8, 0), (18, -12)]  # someone else, and the speaker's face above and right of the voice
    people.voice = 12
    await settled(people, 18, -12)
    await held(people, 18, -12)


async def test_a_voice_beyond_the_limits_turns_the_head_as_far_as_they_allow(room: tuple[Animator, Room]) -> None:
    _, people = room
    people.voice = -80
    people.faces = [(-60, 30)]
    await settled(people, -LIMITS.angle_deg, -5 + LIMITS.angle_deg)  # listening, and up to the face's height
    await held(people, -LIMITS.angle_deg, -5 + LIMITS.angle_deg)
    assert all(abs(p.yaw) <= LIMITS.angle_deg and abs(p.pitch) <= LIMITS.angle_deg for p in people.robot.targets)


async def test_a_noisy_voice_from_one_place_keeps_the_head_still(room: tuple[Animator, Room]) -> None:
    _, people = room
    scatter = random.Random(3)
    people.noise = lambda n: scatter.uniform(-6, 6)  # the array's readings scatter around the voice
    people.voice = 10
    await asyncio.sleep(3)  # turned, and settled
    before = len(people.robot.targets)
    await asyncio.sleep(1)
    yaws = [p.yaw for p in people.robot.targets[before:]]
    assert abs(yaws[-1] - 10) < 5, "toward the voice"
    assert max(yaws) - min(yaws) < 0.5, "no jitter"


async def test_asleep_nothing_is_read_and_the_head_looks_ahead(room: tuple[Animator, Room]) -> None:
    animator, people = room
    people.voice = 15
    await settled(people, 15)
    animator.waking(Waking.ASLEEP)
    await asyncio.sleep(0.3)  # a reading in flight lands
    heard = people.heard
    await settled(people, 0)
    await asyncio.sleep(0.5)
    assert people.heard == heard, "asleep, the array is not read"
    assert abs(people.robot.at.yaw) < 1

    people.voice = None
    animator.waking(Waking.AWAKE)
    await held(people, 0)  # woken again, it looks ahead until someone speaks


async def test_its_own_voice_is_not_followed_while_it_speaks(room: tuple[Animator, Room]) -> None:
    animator, people = room
    animator.behavior(Behavior.SPEAKING)
    people.voice = 15
    await asyncio.sleep(1)
    assert people.heard == 0, "the array is not read while it speaks"
    assert all(abs(p.yaw) <= 3 for p in people.robot.targets), "only its sway"


async def test_without_the_arrays_direction_the_head_keeps_its_attitude() -> None:
    robot = RecordingRobot()
    people = Room(robot)
    people.faces = [(15, -10)]
    animator = Animator(SafeRobot(robot), eyes=RoomEyes(people))  # a camera, but no direction of arrival
    animator.connected(True)
    animator.waking(Waking.AWAKE)
    animator.behavior(Behavior.LISTENING)
    beating = asyncio.create_task(heartbeat(animator))
    await animator.start()
    try:
        await until(lambda: len(robot.targets) > 30)
    finally:
        beating.cancel()
        await animator.close()
    assert {p.yaw for p in robot.targets} == {0}, "listening, ahead: the faces seen do not turn it"


async def test_voices_from_two_places_at_once_do_not_turn_the_head(room: tuple[Animator, Room]) -> None:
    _, people = room
    people.noise = lambda n: 12 if n % 2 else -12  # one person at 18, another at -6, speaking over each other
    people.voice = 6
    await held(people, 0)
