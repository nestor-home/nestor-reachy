"""How far the body turns to people: a glance when woken, the head up in a conversation or when anything else occupies
it, back to sleep at once after a quick request; what became of a turn, the voice's sway, the assistant's moves."""

import asyncio
import math
import struct
from collections.abc import Callable

import pytest
from nestor_satellite import Attention, Behavior, Expression, Meaning, Use

from nestor_reachy import REST, Animator, SafeRobot, Vocabulary
from nestor_reachy.pose import EXPRESSIONS, GESTURES, Clip, Gesture, Pose, Sound, keyframes

from .doubles import Clock, RecordingRobot, frames, linked, on_the_clock, reach, run_for, spread, until

VOICE = frozenset({Use.VOICE})


def woken(animator: Animator) -> None:
    """As the SDK tells a wake: a glance, then the voice engaging it."""
    animator.attention(Attention.GLANCE)
    animator.engaged(VOICE)


def test_woken_it_glances_then_gives_its_full_attention_as_the_exchange_goes_on_and_lowers_its_head_asleep() -> None:
    clock = Clock()
    played: list[tuple[bytes, int]] = []
    animator = linked(clock, cue=lambda pcm, rate: played.append((pcm, rate)))
    asleep = run_for(animator, clock, 2)[-1]
    woken(animator)
    glancing = run_for(animator, clock, 0.6)
    glance = run_for(animator, clock, 1.5)[-1]
    assert spread(glancing[-1]) > 0.8 and spread(asleep) < 0, "the antennas up within a moment"
    assert 2 < asleep.pitch - glance.pitch < 8, "the head barely lifts"

    animator.attention(Attention.CONVERSATION)
    conversation = run_for(animator, clock, 2)[-1]
    assert conversation.pitch < 0 and conversation.z > glance.z + 3, "the head up"

    animator.engaged(frozenset())
    assert abs(run_for(animator, clock, 3)[-1].pitch - asleep.pitch) < 0.5, "asleep again"
    woken(animator)
    assert abs(run_for(animator, clock, 2)[-1].pitch - glance.pitch) < 0.5, "the next wake is a glance again"
    assert played == [], "silent: a sound would cover a request said in the same breath"


@pytest.mark.parametrize("use", [Use.CALL, Use.LIVE, Use.SNAPSHOT, Use.TOOL])
def test_anything_else_that_occupies_it_lifts_its_head_fully(use: Use) -> None:
    clock = Clock()
    animator = linked(clock)
    animator.engaged(frozenset({use}))
    assert run_for(animator, clock, 2)[-1].pitch < 0


def test_a_glance_lasts_through_the_answer_and_what_became_of_it_then_it_sleeps_again() -> None:
    clock = Clock()
    animator = linked(clock)
    woken(animator)
    glance = run_for(animator, clock, 2)[-1]
    animator.behavior(Behavior.SPEAKING)
    for meaning in Meaning:
        animator.acknowledge(meaning)  # the SDK's sounds alone
    answering = run_for(animator, clock, 2)
    assert all(abs(p.pitch - glance.pitch) < 1.5 for p in answering), "the head neither rises nor nods"
    animator.behavior(Behavior.LISTENING)
    assert abs(run_for(animator, clock, 2)[-1].pitch - glance.pitch) < 2, "listening for a second turn, still a glance"
    animator.engaged(frozenset())  # none came
    assert abs(run_for(animator, clock, 2)[-1].pitch - REST.pitch) < 0.5


def test_once_the_conversation_ends_it_stops_listening_but_a_voice_goes_on_speaking() -> None:
    clock = Clock()
    animator = linked(clock)
    woken(animator)
    animator.behavior(Behavior.LISTENING)
    animator.engaged(frozenset({Use.LIVE}))
    animator.engaged(frozenset())
    animator.behavior(Behavior.SPEAKING)
    animator.played(loud(1.0), 16000)
    moving = run_for(animator, clock, 1)
    assert reach(moving) > 0.5, "speaking, asleep or not"


def loud(seconds: float) -> bytes:
    n = int(seconds * 16000)
    return struct.pack(f"<{n}h", *(int(16000 * math.sin(2 * math.pi * 200 * i / 16000)) for i in range(n)))


def test_while_its_voice_plays_the_head_sways_with_it_and_is_calm_in_silence() -> None:
    clock = Clock()
    animator = linked(clock, Behavior.SPEAKING)
    animator.engaged(frozenset({Use.LIVE}))
    run_for(animator, clock, 2)
    calm = run_for(animator, clock, 1)
    animator.played(loud(2.0), 16000)
    swaying = run_for(animator, clock, 2)
    assert reach(calm) < 0.2 and reach(swaying) > 1


def test_a_move_with_its_own_sound_plays_it_but_never_over_the_voice() -> None:
    clock = Clock()
    played: list[tuple[bytes, int]] = []
    chirp = Sound(b"\x02\x00" * 80, 8000)
    vocabulary = Vocabulary({**EXPRESSIONS, Expression.JOY: Clip(keyframes(Pose(roll=5)).samples, chirp)})
    animator = linked(clock, vocabulary=vocabulary, cue=lambda pcm, rate: played.append((pcm, rate)))
    animator.expression(Expression.JOY, 1.0)
    assert played == [(chirp.pcm, chirp.rate)]
    animator.behavior(Behavior.SPEAKING)
    animator.expression(Expression.JOY, 1.0)
    animator.expression(Expression.SIGH, 1.0)  # drawn: no sound
    assert len(played) == 1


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
    assert reach(moved) > 3.5, "the head moved while it was shown"


async def test_asked_while_the_head_rises_a_move_returns_once_shown_after_it() -> None:
    clock = Clock()
    motors, animator = on_the_clock(clock)
    motors.waits["goto"] = asyncio.Event()
    await animator.start()
    await until(lambda: ("torque", True) in motors.events and motors.events[-1][0] == "goto")
    nodding = asyncio.create_task(animator.show(Gesture.NOD))
    await asyncio.sleep(0)
    clock.now += GESTURES[Gesture.NOD].duration + 1  # the rise takes longer than the nod
    await asyncio.sleep(0.1)
    early = nodding.done()
    motors.waits["goto"].set()
    try:
        assert not early, "not shown yet: the head is still rising"
        await until(nodding.done, each=frames(clock))
        nodding.result()
    finally:
        await animator.close()
    assert reach(motors.targets) > 4, "the nod, once up"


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
        assert reach(motors.targets[sent:]) > 4, "it nodded to the end"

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
        showing, shown_at = asyncio.create_task(animator.show(shown)), clock.now
        await until(lambda: clock.now > shown_at + 0.2, each=frames(clock, heard=animator))  # halfway through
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
    clock.now += EXPRESSIONS[Expression.JOY].duration
    animator.heartbeat()
    motors.waits["goto"].set()
    try:
        await until(lambda: bool(motors.targets), each=frames(clock, heard=animator))
        assert abs(motors.targets[-1].roll) < 0.5, "over with the words it went with"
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
