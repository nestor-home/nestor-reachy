"""On-device safety: the motor policy (P1 to P5), the watchdog, and a lost robot."""

import asyncio

from nestor_satellite import Behavior, Expression, Meaning, Use

from nestor_reachy import REST, SPEEDS, Animator, Limits, Pose, SafeRobot, Speeds, pose
from nestor_reachy.pose import IDENTIFY_S, RATE_HZ, SLEEP, travel_s
from nestor_reachy.robot import MIN_JERK_PEAK, SOFT_S

from .doubles import Clock, RecordingRobot, laid_down, linked, until

FRAME = 1 / RATE_HZ
FAST = Speeds(1e9, 1e9, 1e9)


async def test_every_target_is_clamped_whatever_computed_it() -> None:
    motors = RecordingRobot()
    robot = SafeRobot(motors, Limits(angle_deg=5, z_mm=2, antenna_rad=0.3), FAST)
    await robot.start()
    await robot.set_target(Pose(roll=40, z=-9, antennas=(1.0, -1.0)))
    assert motors.targets == [Pose(roll=5, z=-2, antennas=(0.3, -0.3))]


async def test_no_axis_moves_faster_than_its_speed_limit() -> None:
    clock, motors = Clock(), RecordingRobot()
    robot = SafeRobot(motors, clock=clock)
    await robot.start()
    for _ in range(60):
        clock.now += FRAME
        await robot.set_target(Pose(roll=-20, pitch=20, yaw=20, z=10, antennas=(-1.0, 1.0)))
    for before, after in zip([REST, *motors.targets], motors.targets, strict=False):
        assert travel_s(before, after) <= FRAME + 1e-9
    assert motors.targets[-1] == Pose(roll=-20, pitch=20, yaw=20, z=10, antennas=(-1.0, 1.0)), "it gets there"


async def test_waking_raises_the_head_in_about_a_third_of_a_second() -> None:
    clock, motors = Clock(), RecordingRobot()
    robot = SafeRobot(motors, clock=clock)
    await robot.start()
    asleep, awake = (pose(Behavior.IDLE, 0.0, engaged=e) for e in (False, True))
    for _ in range(30):
        clock.now += FRAME
        await robot.set_target(asleep)
    frames = 0
    while motors.targets[-1] != awake:
        clock.now += FRAME
        frames += 1
        await robot.set_target(awake)
    assert 0.2 <= frames * FRAME <= 0.4


async def test_a_late_frame_does_not_make_the_head_jump() -> None:
    clock, motors = Clock(), RecordingRobot()
    robot = SafeRobot(motors, clock=clock)
    await robot.start()
    clock.now += 5.0
    await robot.set_target(Pose(pitch=20))
    assert motors.targets[-1].pitch <= 0.1 * SPEEDS.angle_deg_s + 1e-9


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


async def test_asleep_for_a_while_it_lies_down_unpowered_and_rises_when_woken() -> None:
    clock, motors = Clock(), RecordingRobot()
    animator = Animator(SafeRobot(motors, clock=clock), sleep_after_s=300, clock=clock)
    animator.connected(True)
    await animator.start()

    def later() -> None:
        clock.now += 10
        animator.heartbeat()

    await until(lambda: laid_down(motors.events), each=later)
    assert clock.now - 100 >= 300, "not before five minutes asleep"
    sent = len(motors.targets)
    await asyncio.sleep(0.1)
    assert len(motors.targets) == sent, "lying down, nothing is sent"

    animator.engaged(frozenset({Use.VOICE}))

    def frame() -> None:
        clock.now += FRAME
        animator.heartbeat()

    await until(lambda: len(motors.targets) > sent, each=frame)
    await animator.close()
    rise = MIN_JERK_PEAK * travel_s(SLEEP, REST)
    assert ("torque", True) in motors.events[-5:] and ("goto", REST, rise) in motors.events[-5:]
    assert len(motors.targets) > sent, "then the gestures, from rest"


def test_identifying_nodding_or_speaking_keeps_a_sleeping_robot_up() -> None:
    clock = Clock()
    animator = Animator(SafeRobot(RecordingRobot()), sleep_after_s=10, clock=clock)
    animator.connected(True)
    assert not animator.dormant()
    clock.now += 11
    animator.heartbeat()
    animator.identify()
    assert not animator.dormant(), "it wiggles first"
    clock.now += IDENTIFY_S
    animator.behavior(Behavior.SPEAKING)
    assert not animator.dormant(), "Nestor speaks to it"
    animator.behavior(Behavior.IDLE)
    assert not animator.dormant(), "the time asleep counts again from now"
    clock.now += 10
    assert animator.dormant()
    animator.heartbeat()
    animator.acknowledge(Meaning.DONE)
    assert not animator.dormant(), "it rises to nod"


def test_without_a_link_the_robot_stays_at_rest() -> None:
    animator = Animator(SafeRobot(RecordingRobot()), clock=Clock())
    animator.behavior(Behavior.SPEAKING)
    assert animator.resting and animator.target() == REST


def test_a_silent_core_puts_the_robot_back_to_rest_after_two_seconds() -> None:
    clock = Clock()
    animator = linked(clock, Behavior.SPEAKING)
    animator.expression(Expression.EXCITED, 1.0)
    clock.now += 1.9
    assert animator.target() != REST, "still within the watchdog's patience"
    clock.now += 0.2
    assert animator.target() == REST
    clock.now += 1.0
    animator.heartbeat()
    assert animator.target() == pose(Behavior.IDLE, clock.now), "back to sleeping, the gesture forgotten"


def test_a_dropped_link_rests_the_robot_at_once() -> None:
    clock = Clock()
    animator = linked(clock, Behavior.SPEAKING)
    animator.heartbeat()
    animator.connected(False)
    assert animator.target() == REST


def test_heartbeats_keep_the_gesture_going() -> None:
    clock = Clock()
    animator = linked(clock, Behavior.SPEAKING)
    for _ in range(10):
        clock.now += 0.5
        animator.heartbeat()
    animator.beat()
    clock.now += 0.1
    animator.heartbeat()
    assert animator.target().pitch > pose(Behavior.SPEAKING, clock.now).pitch + 3, "nodding, five seconds on"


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
    assert max(p.antennas[1] - p.antennas[0] for p in robot.targets) > 1.0, "the laugh did not move the antennas"


async def test_losing_the_robot_does_not_break_anything() -> None:
    robot = RecordingRobot()
    robot.breaks.add("present")  # gone from the first call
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
    for _ in range(20):
        clock.now += IDENTIFY_S / 20 * 0.9
        poses.append(animator.target())
    assert animator.resting, "no link yet: the watchdog keeps the head at rest"
    assert all((p.roll, p.pitch, p.yaw, p.z) == (0, 0, 0, 0) for p in poses)
    assert max(abs(p.antennas[1] - REST.antennas[1]) for p in poses) > 0.4
    clock.now += IDENTIFY_S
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


async def test_the_head_rises_from_where_a_hand_left_it_no_faster_than_its_speeds() -> None:
    motors = RecordingRobot()
    motors.at = moved = Pose(roll=-30, pitch=30, yaw=60, z=-40, antennas=(-3.0, 3.0))  # by hand, motors off
    await SafeRobot(motors).start()
    [(_, pose, duration)] = [e for e in motors.events if e[0] == "goto"]
    assert pose == REST and duration >= MIN_JERK_PEAK * travel_s(moved, REST) > SOFT_S


async def test_the_head_lies_down_no_faster_than_its_speeds() -> None:
    motors = RecordingRobot()
    robot = SafeRobot(motors)
    await robot.start()
    await robot.close()
    [(_, duration)] = [e for e in motors.events if e[0] == "lie down"]
    assert duration >= MIN_JERK_PEAK * travel_s(REST, SLEEP) > SOFT_S, "44 mm down: longer than 2 s"


async def test_a_robot_lost_on_the_way_lies_down_with_its_motors_off() -> None:
    motors = RecordingRobot()
    animator = Animator(SafeRobot(motors))
    animator.connected(True)
    motors.breaks.add("set")  # a passing error from the daemon
    await animator.start()
    await until(lambda: animator.lost)
    assert laid_down(motors.events)
    await animator.close()


async def test_asked_to_identify_while_lying_down_it_rises_then_wiggles() -> None:
    clock = Clock()
    motors = RecordingRobot(clock=clock)  # a motion takes its time
    animator = Animator(SafeRobot(motors, clock=clock), sleep_after_s=1, clock=clock)
    await animator.start()  # not paired yet: no link

    def frame() -> None:
        clock.now += FRAME

    await until(lambda: ("torque", False) in motors.events, each=frame)
    animator.identify()
    await until(lambda: any(abs(p.antennas[1] - REST.antennas[1]) > 0.2 for p in motors.targets), each=frame)  # once up
    await animator.close()
