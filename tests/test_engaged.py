"""The body shows what occupies the device: the head is up while anything does, down once nothing does."""

import asyncio
from collections.abc import Callable

import pytest
from nestor_satellite import Behavior, Expression, Meaning, Use

from nestor_reachy import REST, Animator, SafeRobot, pose
from nestor_reachy.pose import EXPRESSION_S, Gesture

from .doubles import Clock, RecordingRobot, frames, linked, on_the_clock, reach, until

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


@pytest.mark.parametrize(
    ("meaning", "gesture"),
    [(Meaning.HEARD, Gesture.TILT), (Meaning.DONE, Gesture.NOD), (Meaning.FAILED, Gesture.SHAKE)],
    ids=["heard, it tilts its head", "done, it nods", "no answer, it shakes its head"],
)
def test_it_shows_what_became_of_a_turn_with_its_gesture(meaning: Meaning, gesture: Gesture) -> None:
    clock = Clock()
    animator = linked(clock)
    animator.engaged(VOICE)
    animator.behavior(Behavior.THINKING)
    clock.now += 1
    animator.acknowledge(meaning)
    clock.now += gesture.duration / 4
    assert animator.target() == pose(Behavior.THINKING, clock.now, engaged=True, gesture=gesture,
                                     gesture_age=gesture.duration / 4)  # fmt: skip
    clock.now += gesture.duration
    animator.heartbeat()
    assert animator.target() == pose(Behavior.THINKING, clock.now, engaged=True), "then the attitude again"


def test_still_at_work_it_tilts_its_head_only_once_a_gesture_is_over_but_an_outcome_cuts_in() -> None:
    clock = Clock()
    animator = linked(clock)
    animator.engaged(VOICE)
    clock.now += 1
    animator.acknowledge(Meaning.DONE)
    clock.now += Gesture.NOD.duration / 4
    animator.acknowledge(Meaning.HEARD)
    assert animator.target() == pose(Behavior.IDLE, clock.now, engaged=True, gesture=Gesture.NOD,
                                     gesture_age=Gesture.NOD.duration / 4), "the nod goes on"  # fmt: skip
    animator.acknowledge(Meaning.FAILED)
    clock.now += 0.1
    assert animator.target().yaw - pose(Behavior.IDLE, clock.now, engaged=True).yaw > 3, "the shake cuts in"
    clock.now += Gesture.SHAKE.duration
    animator.heartbeat()
    animator.acknowledge(Meaning.HEARD)
    clock.now += Gesture.TILT.duration / 2
    assert animator.target() == pose(Behavior.IDLE, clock.now, engaged=True, gesture=Gesture.TILT,
                                     gesture_age=Gesture.TILT.duration / 2), "once it is over"  # fmt: skip


@pytest.mark.parametrize("shown", [Gesture.NOD, Gesture.SHAKE, Expression.JOY])
async def test_a_move_the_assistant_asks_for_returns_once_shown_on_the_robot(shown: Gesture | Expression) -> None:
    clock = Clock()
    motors, animator = on_the_clock(clock)
    await animator.start()
    try:
        await until(lambda: bool(motors.targets), each=frames(clock, heard=animator))
        sent = len(motors.targets)
        showing = asyncio.create_task(animator.show(shown))
        await until(showing.done, each=frames(clock))  # the core waits for the result, silent
        showing.result()
        moved = motors.targets[sent:]
    finally:
        await animator.close()
    assert reach(moved) > 5, "the head moved while it was shown"


async def test_asked_while_the_head_rises_a_move_returns_once_shown_after_it() -> None:
    clock = Clock()
    motors, animator = on_the_clock(clock)
    motors.waits["goto"] = asyncio.Event()
    await animator.start()
    await until(lambda: ("torque", True) in motors.events and motors.events[-1][0] == "goto")
    nodding = asyncio.create_task(animator.show(Gesture.NOD))
    await asyncio.sleep(0)
    clock.now += Gesture.NOD.duration + 1  # the rise takes longer than the nod
    await asyncio.sleep(0.1)
    early = nodding.done()
    motors.waits["goto"].set()
    try:
        assert not early, "not shown yet: the head is still rising"
        await until(nodding.done, each=frames(clock))
        nodding.result()
    finally:
        await animator.close()
    assert reach(motors.targets) > 5, "the nod, once up"


async def test_a_move_lasts_while_the_core_waits_in_silence_but_a_lost_link_rests_the_robot_and_fails_it() -> None:
    clock = Clock()
    motors = RecordingRobot(clock=clock)
    animator = Animator(SafeRobot(motors, clock=clock), watchdog_s=0.5, clock=clock)
    animator.connected(True)
    await animator.start()
    try:
        await until(lambda: bool(motors.targets), each=frames(clock, heard=animator))
        sent = len(motors.targets)
        nodding = asyncio.create_task(animator.show(Gesture.NOD))  # longer than the watchdog's patience
        await until(nodding.done, each=frames(clock))
        nodding.result()
        assert reach(motors.targets[sent:]) > 5, "it nodded to the end"

        animator.heartbeat()
        shaking = asyncio.create_task(animator.show(Gesture.SHAKE))
        await asyncio.sleep(0.05)
        animator.connected(False)
        with pytest.raises(RuntimeError, match="link"):
            await asyncio.wait_for(shaking, 1)
        assert animator.resting and animator.target() == REST
    finally:
        await animator.close()


@pytest.mark.parametrize(
    ("shown", "replace"),
    [
        (Gesture.SHAKE, lambda animator: animator.acknowledge(Meaning.DONE)),
        (Expression.JOY, lambda animator: animator.expression(Expression.SIGH, 1.0)),
        (Gesture.NOD, lambda animator: asyncio.ensure_future(animator.show(Gesture.SHAKE))),
    ],
)
async def test_a_move_cut_short_by_another_says_so(
    shown: Gesture | Expression, replace: Callable[[Animator], object]
) -> None:
    clock = Clock()
    motors, animator = on_the_clock(clock)
    await animator.start()
    try:
        await until(lambda: bool(motors.targets), each=frames(clock, heard=animator))
        showing = asyncio.create_task(animator.show(shown))
        await until(lambda: clock.now > 103, each=frames(clock, heard=animator))
        replace(animator)
        with pytest.raises(RuntimeError, match="another move"):
            await asyncio.wait_for(showing, 1)
    finally:
        await animator.close()


async def test_the_cores_own_expression_is_not_held_back_while_the_head_rises() -> None:
    clock = Clock()
    motors, animator = on_the_clock(clock)
    motors.waits["goto"] = asyncio.Event()
    await animator.start()
    await until(lambda: ("torque", True) in motors.events and motors.events[-1][0] == "goto")
    animator.expression(Expression.JOY, 1.0)  # timed with what it says
    clock.now += EXPRESSION_S
    animator.heartbeat()
    motors.waits["goto"].set()
    try:
        await until(lambda: bool(motors.targets), each=frames(clock, heard=animator))
        assert animator.target() == pose(Behavior.IDLE, clock.now), "over with the words it went with"
    finally:
        await animator.close()


async def test_a_robot_that_cannot_move_or_is_stopped_midway_says_so() -> None:
    robot = SafeRobot(RecordingRobot())
    animator = Animator(robot)
    animator.connected(True)
    shaking = asyncio.create_task(animator.show(Gesture.SHAKE))
    await asyncio.sleep(0.1)
    robot.halt()
    with pytest.raises(RuntimeError, match="motors are off"):
        await shaking
    with pytest.raises(RuntimeError, match="motors are off"):
        await animator.show(Gesture.NOD)


async def test_a_move_under_way_when_the_driver_stops_fails_at_once() -> None:
    clock = Clock()
    motors, animator = on_the_clock(clock)
    await animator.start()
    await until(lambda: bool(motors.targets), each=frames(clock, heard=animator))
    shaking = asyncio.create_task(animator.show(Gesture.SHAKE))
    await asyncio.sleep(0.05)
    await animator.close()
    with pytest.raises(RuntimeError, match="motors are off"):
        await asyncio.wait_for(shaking, 1)
