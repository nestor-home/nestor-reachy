"""On-device safety: the motor policy (P1 to P5), the watchdog, and a lost robot."""

import asyncio
import contextlib
import itertools

import pytest
from nestor_satellite import Behavior, Expression, Use

from nestor_reachy import CEILING, LIMITS, REST, Animator, Pose, SafeRobot
from nestor_reachy.pose import (
    ASLEEP,
    EXPRESSIONS,
    FULL,
    GLANCE,
    IDENTIFY,
    RATE_HZ,
    SLEEP,
    Gesture,
    base,
    travel_s,
)
from nestor_reachy.robot import SOFT_S

from .doubles import ANTENNAS_ONLY, Clock, Frames, RecordingRobot, laid_down, linked, run_for, spread, until

FRAME = 1 / RATE_HZ


async def test_every_target_is_clamped_whatever_computed_it() -> None:
    clock, motors = Clock(), RecordingRobot()
    robot = SafeRobot(motors, clock=clock)
    await robot.start()
    for _ in range(30):
        clock.now += FRAME
        await robot.set_target(Pose(roll=90, z=-90, antennas=(2.0, -2.0), x=90))
    assert all(p == p.clamped() for p in motors.targets)
    hanging = LIMITS.antenna_hanging_rad
    assert motors.targets[-1] == Pose(roll=LIMITS.tilt_deg, z=LIMITS.z_mm[0], antennas=(hanging, -hanging), x=30)


async def test_a_pose_the_head_cannot_reach_as_a_whole_is_brought_back_within_reach() -> None:
    clock, motors = Clock(), RecordingRobot()
    motors.beyond = lambda pose: pose.yaw > 10 + pose.z  # the axes coupled: lower, it turns less
    robot = SafeRobot(motors, clock=clock)
    await robot.start()
    for _ in range(30):
        clock.now += FRAME
        await robot.set_target(REST + Pose(yaw=30))
    assert all(motors.reaches(pose) for pose in motors.targets), "never sent out of reach"
    assert 5.5 < motors.at.yaw <= 6, "as far as it reaches on the way"


async def test_a_target_that_jumps_is_joined_never_sent_as_a_jump_nor_faster_than_the_motors_can() -> None:
    clock, motors = Clock(), RecordingRobot()
    robot = SafeRobot(motors, clock=clock)
    await robot.start()
    far = Pose(roll=-20, pitch=-20, yaw=20, z=10, antennas=(-1.0, 1.0))
    for _ in range(30):
        clock.now += FRAME
        await robot.set_target(far)
    steps = [abs(b.pitch - a.pitch) for a, b in itertools.pairwise([REST, *motors.targets])]
    assert steps[0] < 1, "not sent at once"
    assert max(steps) < 34 * 1.875 * FRAME / 0.3 + 0.5, "joined in minimum jerk, in about 0.3 s"
    for before, after in itertools.pairwise([REST, *motors.targets]):
        assert travel_s(before, after, CEILING) <= FRAME + 1e-9
    assert motors.targets[-1] == far, "it gets there"


async def test_waking_raises_the_head_in_about_a_third_of_a_second() -> None:
    clock, motors = Clock(), RecordingRobot()
    robot = SafeRobot(motors, clock=clock)
    await robot.start()
    asleep, awake = base(ASLEEP), base(FULL)
    for _ in range(30):
        clock.now += FRAME
        await robot.set_target(asleep)
    frames = 0
    while motors.at != awake:
        clock.now += FRAME
        frames += 1
        await robot.set_target(awake)
    assert 0.2 <= frames * FRAME <= 0.4


async def test_a_late_frame_does_not_make_the_head_jump() -> None:
    clock, motors = Clock(), RecordingRobot()
    robot = SafeRobot(motors, clock=clock)
    await robot.start()
    for k in range(30):  # turning at 15°/s
        clock.now += FRAME
        await robot.set_target(REST + Pose(yaw=-15 + 0.5 * k))
    clock.now += 1.0  # then a second late, the target gone on as it was
    await robot.set_target(REST + Pose(yaw=15))
    assert motors.at.yaw < 3, "joined from where it was"


async def test_it_starts_softly_before_any_gesture() -> None:
    motors = RecordingRobot()
    animator = Animator(SafeRobot(motors))
    animator.connected(True)
    animator.behavior(Behavior.SPEAKING)
    await animator.start()
    await until(lambda: bool(motors.targets))
    await animator.close()
    assert motors.events[:2] == [("torque", True), ("goto", REST, SOFT_S)], "motors on, then to rest in 2 s"
    assert motors.targets, "then the gestures"


async def test_closing_lays_the_head_down_then_turns_the_motors_off() -> None:
    motors = RecordingRobot()
    animator = Animator(SafeRobot(motors))
    animator.connected(True)
    await animator.start()
    await until(lambda: bool(motors.targets))
    sent = len(motors.targets)
    await animator.close()
    assert laid_down(motors.events) and motors.closed
    assert len(motors.targets) == sent, "no target after the soft stop"


async def test_an_emergency_stop_cuts_the_motors_at_once_and_for_good() -> None:
    motors = RecordingRobot()
    robot = SafeRobot(motors)
    await robot.start()
    events, targets = len(motors.events), len(motors.targets)
    robot.halt()
    await robot.set_target(Pose(pitch=10))
    await robot.start()
    await robot.close()
    assert motors.events[events:] == [("torque", False)], "the motors off, no motion, never on again"
    assert len(motors.targets) == targets and motors.closed


async def test_an_emergency_stop_while_the_head_rises_leaves_the_motors_off() -> None:
    motors = RecordingRobot()
    motors.waits["goto"] = asyncio.Event()
    robot = SafeRobot(motors)
    rising = asyncio.create_task(robot.start())
    await asyncio.sleep(0)
    robot.halt()
    motors.waits["goto"].set()
    await rising
    await robot.set_target(Pose(pitch=-5))
    assert motors.events[-1] == ("torque", False) and not motors.targets


async def test_no_target_is_sent_before_the_head_has_risen() -> None:
    motors = RecordingRobot()
    await SafeRobot(motors).set_target(Pose(pitch=-5))
    assert not motors.events and not motors.targets, "the motors stay off, the head where it is"


async def lain_down(clock: Clock, motors: RecordingRobot) -> Animator:
    """An animator over `motors` that lay down, unpowered, after five minutes asleep."""
    animator = Animator(SafeRobot(motors, clock=clock), sleep_after_s=300, clock=clock)
    animator.connected(True)
    await animator.start()

    def later() -> None:
        clock.now += 10
        animator.heartbeat()

    await until(lambda: laid_down(motors.events), each=later)
    assert clock.now - 100 >= 300, "not before five minutes asleep"
    return animator


async def test_asleep_for_a_while_it_lies_down_unpowered_and_a_glance_lifts_its_antennas_alone_at_once() -> None:
    clock, motors = Clock(), RecordingRobot()
    animator = await lain_down(clock, motors)
    sent = len(motors.targets)
    await asyncio.sleep(0.1)
    assert len(motors.targets) == sent, "lying down, nothing is sent"

    animator.engaged(frozenset({Use.VOICE}))
    lain = len(motors.events)
    with Frames(clock, heard=animator) as frames:
        await frames.until(lambda: abs(motors.at.antennas[1] - base(GLANCE).antennas[1]) < 0.05)
        await animator.close()
    risen = motors.events[lain : motors.events.index(("torque", True, ANTENNAS_ONLY)) + 1]
    assert risen == [("torque", True, ANTENNAS_ONLY)], "the antennas on at once, no soft start of the head to wait for"
    assert motors.events.count(("torque", True)) == 1, "the head's motors left off since it lay down"
    assert all((p.pitch, p.z) == (SLEEP.pitch, SLEEP.z) for p in motors.targets[sent:]), "the head stays lying"


async def test_once_the_conversation_goes_on_the_head_rises_softly_from_where_it_lies() -> None:
    clock = Clock()
    motors = RecordingRobot(clock=clock)
    animator = await lain_down(clock, motors)
    animator.engaged(frozenset({Use.VOICE}))
    with Frames(clock, heard=animator) as frames:
        await frames.until(lambda: ("torque", True, ANTENNAS_ONLY) in motors.events)
        animator.engaged(frozenset({Use.VOICE, Use.CONVERSATION}))
        await frames.until(lambda: motors.at.pitch < 0)
        await animator.close()
    assert ("goto", REST, SOFT_S) in motors.events, "the head rises as in P2, then up"


async def test_rising_from_a_glance_a_move_waits_for_the_head_and_a_stop_lays_the_whole_head_down() -> None:
    clock, motors = Clock(), RecordingRobot()
    animator = await lain_down(clock, motors)
    animator.engaged(frozenset({Use.VOICE}))
    with Frames(clock, heard=animator) as frames:
        await frames.until(lambda: ("torque", True, ANTENNAS_ONLY) in motors.events)
        motors.waits["goto"] = asyncio.Event()  # the head rising takes its time
        animator.engaged(frozenset({Use.VOICE, Use.TOOL}))  # the assistant's tool: the head is needed
        nod = asyncio.create_task(animator.show(Gesture.NOD))
        await frames.until(lambda: motors.events[-1][0] == "goto")
    clock.now += 5  # longer than the nod
    await asyncio.sleep(0.1)
    assert not nod.done(), "not shown while the head rises"
    closing = asyncio.create_task(animator.close())  # stopped while it rises
    await asyncio.sleep(0)
    motors.waits["goto"].set()
    await closing
    assert motors.events[-2:] == [("lie down", SOFT_S), ("torque", False)], "the whole head lies down, not dropped"
    with contextlib.suppress(RuntimeError):
        await nod


async def test_lying_asleep_it_raises_its_head_to_speak_unprompted() -> None:
    clock, motors = Clock(), RecordingRobot()
    animator = await lain_down(clock, motors)
    lain = len(motors.events)
    animator.behavior(Behavior.SPEAKING)  # an announcement, no wake before it
    with Frames(clock, heard=animator) as frames:
        await frames.until(lambda: ("goto", REST, SOFT_S) in motors.events[lain:])
        await animator.close()


async def test_without_a_second_turn_the_antennas_fold_and_lose_their_power_as_it_sleeps_again() -> None:
    clock, motors = Clock(), RecordingRobot()
    animator = await lain_down(clock, motors)
    animator.engaged(frozenset({Use.VOICE}))
    with Frames(clock, heard=animator) as frames:
        await frames.until(lambda: ("torque", True, ANTENNAS_ONLY) in motors.events)
        animator.behavior(Behavior.SPEAKING)
        await frames.run(30)  # the answer, the antennas still up
        assert not laid_down(motors.events)
        perked = motors.events.index(("torque", True, ANTENNAS_ONLY))
        animator.engaged(frozenset())
        animator.behavior(Behavior.IDLE)  # the answer played: asleep again
        await frames.run(RATE_HZ)
        try:
            assert laid_down(motors.events), "at once, not five minutes later"
            assert motors.events[-2][-1] == ANTENNAS_ONLY, "the antennas fold"
            await frames.run(90)  # then 3 s asleep
            assert ("torque", True) not in motors.events[perked:], "the head never rose"
            assert motors.events.count(("torque", True, ANTENNAS_ONLY)) == 1, "nor the antennas again"
        finally:
            await animator.close()


def test_identifying_or_speaking_keeps_a_sleeping_robot_up() -> None:
    clock = Clock()
    animator = Animator(SafeRobot(RecordingRobot()), sleep_after_s=10, clock=clock)
    animator.connected(True)
    assert not animator.dormant()
    clock.now += 11
    animator.heartbeat()
    animator.identify()
    assert not animator.dormant(), "it wiggles first"
    clock.now += IDENTIFY.duration + 0.01
    animator.behavior(Behavior.SPEAKING)
    assert not animator.dormant(), "Nestor speaks to it"
    animator.behavior(Behavior.IDLE)
    assert not animator.dormant(), "the time asleep counts again from now"
    clock.now += 10
    assert animator.dormant()


def test_without_a_link_the_robot_stays_at_rest() -> None:
    animator = Animator(SafeRobot(RecordingRobot()), clock=Clock())
    animator.behavior(Behavior.SPEAKING)
    assert animator.resting and animator.target() == REST


def test_a_silent_core_puts_the_robot_back_to_rest_after_two_seconds() -> None:
    clock = Clock()
    animator = linked(clock, Behavior.SPEAKING)
    animator.expression(Expression.SIGH, 1.0)
    clock.now += 1.5
    assert animator.target() != REST, "still within the watchdog's patience"
    clock.now += 0.6
    assert animator.target() == REST
    after = run_for(animator, clock, 2)
    assert all(abs(p.pitch - REST.pitch) < 0.5 and p.antennas == REST.antennas for p in after), "the gesture forgotten"


def test_a_dropped_link_rests_the_robot_at_once() -> None:
    clock = Clock()
    animator = linked(clock, Behavior.SPEAKING)
    animator.heartbeat()
    animator.connected(False)
    assert animator.target() == REST


def test_heartbeats_keep_the_gesture_going() -> None:
    clock = Clock()
    animator = linked(clock, Behavior.SPEAKING)
    run_for(animator, clock, 5)
    animator.expression(Expression.EXCITED, 1.0)
    excited = run_for(animator, clock, EXPRESSIONS[Expression.EXCITED].duration)
    assert spread(max(excited, key=spread)) - spread(excited[0]) > 0.3, "excited, five seconds on"


async def test_the_robot_is_animated_at_30_hz() -> None:
    robot = RecordingRobot()
    animator = Animator(SafeRobot(robot))
    animator.connected(True)
    animator.behavior(Behavior.SPEAKING)
    await animator.start()
    await asyncio.sleep(0.2)
    animator.expression(Expression.JOY, 1.0)
    await asyncio.sleep(0.6)
    await animator.close()

    assert len(robot.targets) > 15, "no stream of poses at about 30 Hz"
    spreads = [spread(p) for p in robot.targets]
    assert max(spreads) - min(spreads) > 0.8, "the laugh did not move the antennas"


async def test_losing_the_robot_does_not_break_anything() -> None:
    robot = RecordingRobot()
    robot.breaks.add("torque")  # gone from the first call
    animator = Animator(SafeRobot(robot))
    await animator.start()
    await until(lambda: animator.lost)
    animator.behavior(Behavior.SPEAKING)
    animator.beat()
    await animator.close()
    assert animator.lost and robot.closed and not robot.targets


async def test_closed_before_its_first_frame_the_robot_still_lies_down_unpowered() -> None:
    robot = RecordingRobot()  # the daemon turned its motors on when it started
    await Animator(SafeRobot(robot)).close()
    assert laid_down(robot.events) and ("torque", True) not in robot.events and not robot.targets and robot.closed


def test_asked_to_identify_while_waiting_to_pair_it_wiggles_its_antennas_head_at_rest() -> None:
    clock = Clock()
    animator = Animator(SafeRobot(RecordingRobot()), clock=clock)
    animator.identify()
    poses = []
    for _ in range(int(1.8 * RATE_HZ)):  # about 2 s, as the SDK asks for a few seconds
        clock.now += FRAME
        poses.append(animator.target())
    assert animator.resting, "no link yet: the watchdog keeps the head at rest"
    assert all((p.roll, p.pitch, p.yaw, p.z) == (REST.roll, REST.pitch, REST.yaw, REST.z) for p in poses)
    left = [p.antennas[1] for p in poses]
    assert max(left) - min(left) > 1.0, "wide: seen from across the room"
    assert -min(left) < LIMITS.antenna_hanging_rad, "within the robot's range, not cut at its edge"
    assert max(left[-9:]) - min(left[-9:]) > 0.3, "still wiggling after 1.5 s"
    clock.now += IDENTIFY.duration
    assert animator.target() == REST, "then still again"


async def test_a_halt_while_the_motors_turn_on_keeps_the_head_still_and_the_motors_off() -> None:
    motors = RecordingRobot()
    motors.waits["torque"] = asyncio.Event()
    robot = SafeRobot(motors)
    starting = asyncio.create_task(robot.start())
    await asyncio.sleep(0)
    robot.halt()  # the motors may come on after it, the thread being under way
    motors.waits["torque"].set()
    await starting
    assert not [e for e in motors.events if e[0] == "goto"], "no rise after the halt"
    assert motors.events[-1] == ("torque", False)


async def test_stopped_while_lying_down_the_motors_still_go_off() -> None:
    motors = RecordingRobot()
    robot = SafeRobot(motors)
    await robot.start()
    motors.waits["lie down"] = asyncio.Event()
    resting = asyncio.create_task(robot.rest())  # P5, as the animation loop does
    await asyncio.sleep(0)
    resting.cancel()  # the program stops meanwhile
    closing = asyncio.create_task(robot.close())
    await asyncio.sleep(0)
    motors.waits["lie down"].set()
    await closing
    assert motors.events[-1] == ("torque", False) and motors.closed


async def test_a_lie_down_that_fails_still_turns_the_motors_off() -> None:
    motors = RecordingRobot()
    robot = SafeRobot(motors)
    await robot.start()
    motors.breaks.add("lie down")
    await robot.close()
    assert motors.events[-1] == ("torque", False) and motors.closed


async def test_the_head_rises_softly_from_where_a_hand_left_it_then_lies_down_softly() -> None:
    motors = RecordingRobot()
    motors.at = Pose(roll=-30, pitch=30, yaw=60, z=-40, antennas=(-3.0, 3.0))  # by hand, motors off
    robot = SafeRobot(motors)
    await robot.start()
    await robot.close()
    moves = [e for e in motors.events if e[0] in ("goto", "lie down")]
    assert moves == [("goto", REST, SOFT_S), ("lie down", SOFT_S)]


async def test_a_robot_lost_on_the_way_lies_down_with_its_motors_off() -> None:
    motors = RecordingRobot()
    animator = Animator(SafeRobot(motors))
    animator.connected(True)
    motors.breaks.add("set")  # a passing error from the daemon
    await animator.start()
    await until(lambda: animator.lost)
    assert laid_down(motors.events)
    await animator.close()


@pytest.mark.parametrize("asked", ["lying", "lying down"])
async def test_asked_to_identify_while_lying_down_it_wiggles_its_antennas_alone_in_full(asked: str) -> None:
    clock = Clock()
    motors = RecordingRobot(clock=clock)  # a motion takes its time
    if asked == "lying down":
        motors.waits["lie down"] = asyncio.Event()
    animator = Animator(SafeRobot(motors, clock=clock), sleep_after_s=1, clock=clock)
    with Frames(clock) as frames:
        await animator.start()  # not paired yet: no link
        if asked == "lying":
            await frames.until(lambda: laid_down(motors.events))
            animator.identify()
            lain = len(motors.events)
        else:
            await frames.until(lambda: motors.events[-1:] == [("lie down", SOFT_S)])
            animator.identify()  # asked as the head goes down
            lain = len(motors.events) + 1  # once its motors are off
            motors.waits.pop("lie down").set()
        sent = len(motors.targets)
        await frames.run(round((IDENTIFY.duration + SOFT_S + 3) * RATE_HZ))  # its wiggle, its fold, then 3 s asleep
        await animator.close()
    after = motors.events[lain:]
    assert after[:1] == [("torque", True, ANTENNAS_ONLY)] and ("torque", True) not in after, "antennas alone"
    assert after.count(("torque", True, ANTENNAS_ONLY)) == 1, "the antennas fold once, for good"
    assert all(p.pitch == SLEEP.pitch for p in motors.targets[sent:]), "the head left lying"
    right = [p.antennas[1] for p in motors.targets[sent:]]
    assert max(right) - min(right) > 1.0, "the whole wiggle, wide"


async def test_a_lie_down_whose_motors_would_not_turn_off_is_tried_again() -> None:
    motors = RecordingRobot()
    robot = SafeRobot(motors)
    await robot.start()
    motors.breaks.add("torque")  # the motors do not answer, once
    with contextlib.suppress(ConnectionError):
        await robot.rest()
    motors.breaks.clear()
    await robot.close()
    assert motors.events.count(("torque", False)) == 2 and motors.events[-1] == ("torque", False), "off in the end"


async def test_a_day_with_the_robot_each_motor_on_only_while_needed_and_down_after_its_time() -> None:
    clock = Clock()
    motors = RecordingRobot(clock=clock)
    animator = Animator(SafeRobot(motors, clock=clock), sleep_after_s=60, clock=clock)
    animator.connected(True)
    linked = True

    async def run(seconds: float) -> list[tuple[object, ...]]:
        """The events of `seconds` of frames on its clock."""
        start = len(motors.events)
        frames.heard = animator if linked else None
        await frames.run(round(seconds * RATE_HZ))
        return motors.events[start:]

    def lay(events: list[tuple[object, ...]]) -> bool:
        return any(e[0] == "lie down" for e in events)

    with Frames(clock) as frames:
        await animator.start()
        try:
            assert lay(await run(65)), "asleep a minute: it lies down"
            animator.engaged(frozenset({Use.VOICE}))
            glance = await run(2)
            assert glance[0] == ("torque", True, ANTENNAS_ONLY) and ("torque", True) not in glance, "a glance: antennas"
            animator.engaged(frozenset({Use.VOICE, Use.CONVERSATION}))
            rising = await run(5)
            assert ("goto", REST, SOFT_S) in rising, "the conversation goes on: the head rises"
            animator.engaged(frozenset())
            assert not lay(await run(30)), "asleep half a minute: still up, its time counts from now"
            assert lay(await run(35)), "then down after its minute"

            animator.engaged(frozenset({Use.VOICE, Use.CONVERSATION}))
            await run(5)
            linked = False  # the core silent in the middle of a conversation: held at rest
            assert not lay(await run(30))
            down = await run(35)
            assert lay(down), "held at rest a minute: down, the conversation notwithstanding"
            animator.engaged(frozenset({Use.VOICE}))  # still told it is awake, the core still silent
            assert ("torque", True, ANTENNAS_ONLY) not in await run(5), "and it stays down"

            animator.engaged(frozenset())
            animator.identify()
            wiggle = await run(3)
            assert wiggle[0] == ("torque", True, ANTENNAS_ONLY) and ("torque", True) not in wiggle, "identify: antennas"
            assert wiggle[-1] == ("torque", False), "folded again once done"
            assert not await run(10), "then nothing"
        finally:
            await animator.close()
