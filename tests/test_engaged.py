"""The body shows what occupies the device: the head is up while anything does, down once nothing does."""

import asyncio

import pytest
from nestor_satellite import Behavior, Expression, Use

from nestor_reachy import Animator, SafeRobot, pose
from nestor_reachy.pose import Direction, Gesture

from .doubles import Clock, RecordingRobot, heartbeat, linked, until

VOICE = frozenset({Use.VOICE})


def test_it_lifts_its_head_while_anything_occupies_it_and_lowers_it_once_nothing_does() -> None:
    clock = Clock()
    animator = linked(clock)
    assert animator.target().pitch > 8, "unoccupied once welcomed"
    for use in Use:
        animator.engaged(frozenset({use}))
        assert animator.target().pitch < 0, f"{use}: head up on the very next frame"
        animator.engaged(frozenset())
        assert animator.target() == pose(Behavior.IDLE, clock.now)

    animator.engaged(frozenset({Use.CALL}))
    clock.now += 0.1
    assert animator.target() != pose(Behavior.IDLE, clock.now, engaged=True), "the antennas flick up"
    clock.now += 1
    animator.engaged(frozenset({Use.CALL, Use.VOICE}))
    clock.now += 0.1
    assert animator.target() == pose(Behavior.IDLE, clock.now, engaged=True), "already up: no second flick"


def test_once_the_conversation_ends_it_stops_listening_but_a_voice_goes_on_speaking() -> None:
    clock = Clock()
    animator = linked(clock)
    animator.engaged(VOICE)
    animator.behavior(Behavior.LISTENING)
    animator.engaged(frozenset({Use.LIVE}))
    assert animator.target() == pose(Behavior.IDLE, clock.now, engaged=True), "watched, no longer listening"

    animator.behavior(Behavior.SPEAKING)
    animator.engaged(frozenset())
    assert animator.target() == pose(Behavior.SPEAKING, clock.now)


def test_a_quick_action_done_it_nods() -> None:
    clock = Clock()
    animator = linked(clock)
    animator.engaged(VOICE)
    clock.now += 1
    animator.acknowledge()
    clock.now += Gesture.NOD.duration / 4
    assert animator.target() == pose(Behavior.IDLE, clock.now, engaged=True, gesture=Gesture.NOD,
                                     gesture_age=Gesture.NOD.duration / 4)  # fmt: skip
    assert animator.target().pitch > pose(Behavior.IDLE, clock.now, engaged=True).pitch + 4, "the head dips"


@pytest.mark.parametrize("shown", [Gesture.NOD, Expression.JOY, Direction.LEFT])
async def test_a_move_the_assistant_asks_for_returns_once_shown_on_the_robot(
    shown: Gesture | Expression | Direction,
) -> None:
    motors = RecordingRobot()
    animator = Animator(SafeRobot(motors))
    animator.connected(True)
    animator.engaged(frozenset({Use.TOOL}))
    beating = asyncio.create_task(heartbeat(animator))
    await animator.start()
    try:
        await until(lambda: bool(motors.targets))
        sent = len(motors.targets)
        await animator.show(shown)
        moved = motors.targets[sent:]
    finally:
        beating.cancel()
        await animator.close()
    spread = {round(p.pitch, 1) for p in moved} | {round(p.yaw, 1) for p in moved}
    assert len(spread) > 10, "the head moved while it was shown"


async def test_a_robot_that_cannot_move_or_is_stopped_midway_says_so() -> None:
    robot = SafeRobot(RecordingRobot())
    animator = Animator(robot)
    shaking = asyncio.create_task(animator.show(Gesture.SHAKE))
    await asyncio.sleep(0.1)
    robot.halt()
    with pytest.raises(RuntimeError, match="motors are off"):
        await shaking
    with pytest.raises(RuntimeError, match="motors are off"):
        await animator.show(Gesture.NOD)
