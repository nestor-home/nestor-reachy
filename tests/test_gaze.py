"""Awake, it attends to the person who woke it: the head turns to them then onto their face, the array listens toward
them, and no other voice turns it; calm, within its limits, and only while awake.

The senses are doubles placed in a room: people stand at directions from the robot's body, and the ears and the eyes
report them from where the head looks now (the head the robot was last sent to), as the array and the camera in the
head do. Time is real: the senses are read on the animator's own schedule.
"""

import asyncio
import random
from collections.abc import AsyncIterator, Callable, Mapping

import pytest
from nestor_satellite import Behavior, Expression, Use

from nestor_reachy import LIMITS, Animator, Ears, Eyes, SafeRobot
from nestor_reachy.gaze import FIND_S, GAZE_YAW_DEG
from nestor_reachy.motion import HEARD_AFTER_S
from nestor_reachy.pose import EXPRESSIONS, Clip, Gesture, Pose, Sound, keyframes

from .doubles import ANTENNAS_ONLY, RecordingRobot, heartbeat, tone, until


class Room:
    """Who speaks and where faces are, in degrees from the robot's body (yaw positive: left; pitch positive: below);
    and where the array listens, from the body."""

    def __init__(self, robot: RecordingRobot) -> None:
        self.robot = robot
        self.voice: float | None = None
        self.noise: Callable[[int], float] = lambda n: 0.0
        self.faces: list[tuple[float, float]] = []
        self.heard = 0  # how many times the array was read
        self.looked = 0  # how many times faces were looked for
        self.listening: float | None = None  # toward, from the body; `None`: all around


class RoomEars(Ears):
    def __init__(self, room: Room) -> None:
        self.room = room

    async def voice(self) -> float | None:
        room = self.room
        room.heard += 1
        if room.voice is None:
            return None
        return room.voice + room.noise(room.heard) - room.robot.at.yaw

    async def focus(self, direction: float) -> None:
        self.room.listening = direction + self.room.robot.at.yaw

    async def unfocus(self) -> None:
        self.room.listening = None


class RoomEyes(Eyes):
    def __init__(self, room: Room) -> None:
        self.room = room

    async def faces(self) -> list[tuple[float, float]]:
        self.room.looked += 1
        at = self.room.robot.at
        return [(yaw - at.yaw, pitch - at.pitch) for yaw, pitch in self.room.faces]


def wake(animator: Animator) -> None:
    """Woken, and the exchange goes on: full attention."""
    animator.engaged(frozenset({Use.VOICE}))
    animator.engaged(frozenset({Use.VOICE, Use.CONVERSATION}))


@pytest.fixture
async def room() -> AsyncIterator[tuple[Animator, Room]]:
    """A linked animator with ears and eyes in a room, its head up; closed after the test. Wake it to attend."""
    robot = RecordingRobot()
    room = Room(robot)
    animator = Animator(SafeRobot(robot), ears=RoomEars(room), eyes=RoomEyes(room))
    animator.connected(True)
    animator.engaged(frozenset({Use.LIVE}))  # the head up, nobody followed yet
    beating = asyncio.create_task(heartbeat(animator))
    await animator.start()
    yield animator, room
    beating.cancel()
    await animator.close()


async def settled(room: Room, yaw: float, pitch: float | None = None) -> None:
    async with asyncio.timeout(6):
        while not (abs(room.robot.at.yaw - yaw) < 1 and (pitch is None or abs(room.robot.at.pitch - pitch) < 1)):
            await asyncio.sleep(0.01)


async def held(room: Room, yaw: float, pitch: float | None = None, seconds: float = 1.0) -> None:
    """The head stays there."""
    for _ in range(int(seconds * 50)):
        assert abs(room.robot.at.yaw - yaw) < 1 and (pitch is None or abs(room.robot.at.pitch - pitch) < 1)
        await asyncio.sleep(0.02)


async def test_it_turns_to_the_person_who_woke_it_listens_toward_them_and_holds_when_they_stop(
    room: tuple[Animator, Room],
) -> None:
    animator, people = room
    people.voice = 15
    wake(animator)
    await settled(people, 15)
    await until(lambda: people.listening is not None and abs(people.listening - 15) < 9)
    people.voice = None
    await held(people, 15)


async def test_another_voice_elsewhere_turns_nothing_but_the_person_moving_is_followed(
    room: tuple[Animator, Room],
) -> None:
    animator, people = room
    people.voice = 12
    wake(animator)
    await settled(people, 12)
    people.voice = -30  # a television on the other side
    await held(people, 12, seconds=1.5)
    assert people.listening is not None and abs(people.listening - 12) < 9, "still listening toward the person"
    people.voice = -2  # the person walks a little
    await settled(people, -2)
    await until(lambda: people.listening is not None and abs(people.listening + 2) < 9)


async def test_a_voice_that_starts_well_after_the_wake_is_not_followed(room: tuple[Animator, Room]) -> None:
    animator, people = room
    wake(animator)
    await asyncio.sleep(FIND_S + 0.3)
    people.voice = 15  # nobody spoke as it woke: a television starts
    await held(people, 0, seconds=1.5)
    assert people.listening is None, "it listens all around"


async def test_then_it_settles_on_the_persons_face_not_on_another(room: tuple[Animator, Room]) -> None:
    animator, people = room
    people.faces = [(-8, 0), (18, -12)]  # someone else, and the speaker's face above and right of the voice
    people.voice = 12
    wake(animator)
    await settled(people, 18, -12)
    await held(people, 18, -12)


async def test_a_person_far_to_the_side_turns_the_head_as_far_as_a_head_turns_before_the_body(
    room: tuple[Animator, Room],
) -> None:
    animator, people = room
    people.voice = -100
    people.faces = [(-80, 40)]
    wake(animator)
    await settled(people, -GAZE_YAW_DEG)
    await held(people, -GAZE_YAW_DEG)
    assert all(abs(p.yaw) <= GAZE_YAW_DEG and abs(p.pitch) <= LIMITS.tilt_deg for p in people.robot.targets)


async def test_a_noisy_voice_from_one_place_keeps_the_head_still(room: tuple[Animator, Room]) -> None:
    animator, people = room
    scatter = random.Random(3)
    people.noise = lambda n: scatter.uniform(-6, 6)  # the array's readings scatter around the voice
    people.voice = 10
    wake(animator)
    await asyncio.sleep(3)  # turned, and settled
    before = len(people.robot.targets)
    await asyncio.sleep(1)
    yaws = [p.yaw for p in people.robot.targets[before:]]
    assert abs(yaws[-1] - 10) < 5, "toward the voice"
    assert max(yaws) - min(yaws) < 0.5, "no jitter"


async def test_asleep_nothing_is_read_the_head_looks_ahead_and_the_array_listens_all_around(
    room: tuple[Animator, Room],
) -> None:
    animator, people = room
    people.voice = 15
    wake(animator)
    await settled(people, 15)
    animator.engaged(frozenset({Use.LIVE}))  # asleep to the conversation, the head still up
    await until(lambda: people.listening is None)
    await asyncio.sleep(0.3)  # a reading in flight lands
    heard = people.heard
    await settled(people, 0)
    await asyncio.sleep(0.5)
    assert people.heard == heard, "asleep, the array is not read"


async def test_its_own_voice_is_not_followed_while_its_speaker_plays_it(room: tuple[Animator, Room]) -> None:
    animator, people = room
    wake(animator)
    animator.played(tone(0.5, 1.5), 16000)  # its voice, or a sound of its own, written to its speaker
    await asyncio.sleep(HEARD_AFTER_S + 0.05)
    heard, people.voice = people.heard, 15  # from its speaker
    await asyncio.sleep(1)
    assert people.heard == heard, "the array is not read while its speaker plays"
    assert all(abs(p.yaw) <= 2.5 for p in people.robot.targets), "it sways with its voice, it does not turn"


async def test_without_the_arrays_direction_the_head_keeps_its_attitude() -> None:
    robot = RecordingRobot()
    people = Room(robot)
    people.faces = [(15, -10)]
    animator = Animator(SafeRobot(robot), eyes=RoomEyes(people))  # a camera, but no direction of arrival
    animator.connected(True)
    wake(animator)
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
    animator, people = room
    people.noise = lambda n: 12 if n % 2 else -12  # one person at 18, another at -6, speaking over each other
    people.voice = 6
    wake(animator)
    await held(people, 0)


async def glancing(room: Room, expressions: Mapping[Expression, Clip] = EXPRESSIONS) -> Animator:
    """Woken with its motors off: a glance, the antennas alone powered, the head lying."""
    robot = SafeRobot(room.robot)
    await robot.rest()  # lain down, its motors off
    # Its sounds go out as the SDK plays them: through its speaker, which tells the animator what it plays.
    animator = Animator(robot, ears=RoomEars(room), eyes=RoomEyes(room), expressions=expressions,
                        cue=lambda pcm, rate: animator.played(pcm, rate))  # fmt: skip
    animator.connected(True)
    animator.engaged(frozenset({Use.VOICE}))
    await animator.start()
    return animator


async def test_with_its_head_lying_it_looks_for_no_face_until_the_head_rises() -> None:
    robot = RecordingRobot()
    people = Room(robot)
    people.voice = 20
    people.faces = [(20, -5)]
    animator = await glancing(people)
    beating = asyncio.create_task(heartbeat(animator))
    try:
        await until(lambda: people.listening is not None)  # the person placed, by their voice
        await asyncio.sleep(0.6)
        assert people.looked == 0, "lying, the camera sees the body, not people"
        animator.engaged(frozenset({Use.VOICE, Use.CONVERSATION}))
        await until(lambda: people.looked > 0)
    finally:
        beating.cancel()
        await animator.close()


async def test_a_quick_answer_spoken_after_a_glance_leaves_the_head_lying() -> None:
    robot = RecordingRobot()
    animator = await glancing(Room(robot))
    beating = asyncio.create_task(heartbeat(animator))
    try:
        await until(lambda: ("torque", True, ANTENNAS_ONLY) in robot.events)
        animator.behavior(Behavior.SPEAKING)
        animator.engaged(frozenset())  # asleep, its answer still playing
        await asyncio.sleep(0.5)
        assert ("torque", True) not in robot.events
    finally:
        beating.cancel()
        await animator.close()


async def test_its_own_sound_is_not_taken_for_the_person() -> None:
    robot = RecordingRobot()
    people = Room(robot)
    people.voice = 0  # its speaker, while the sound of an expression plays
    laugh = Clip(keyframes(Pose(roll=5)).samples, Sound(tone(0.5, 1.0), 16000))
    animator = await glancing(people, {**EXPRESSIONS, Expression.JOY: laugh})
    animator.expression(Expression.JOY, 1.0)
    beating = asyncio.create_task(heartbeat(animator))
    try:
        await asyncio.sleep(1.0)
        people.voice = 40  # then the person
        await until(lambda: people.listening is not None)
        assert people.listening is not None and abs(people.listening - 40) < 9
    finally:
        beating.cancel()
        await animator.close()


async def test_in_a_glance_the_assistants_move_shows_on_the_antennas_without_raising_the_head() -> None:
    robot = RecordingRobot()
    animator = await glancing(Room(robot))
    beating = asyncio.create_task(heartbeat(animator))
    try:
        await until(lambda: ("torque", True, ANTENNAS_ONLY) in robot.events)
        await asyncio.wait_for(animator.show(Gesture.NOD), 5)
        assert ("torque", True) not in robot.events
    finally:
        beating.cancel()
        await animator.close()
