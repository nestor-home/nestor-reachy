import itertools

from nestor_satellite import Behavior, Expression

from nestor_reachy import LIMITS, REST, Limits, Pose, pose
from nestor_reachy.pose import (
    BEAT_S,
    EXPRESSION_S,
    GLANCE_S,
    IDENTIFY_S,
    PERK_S,
    RATE_HZ,
    Direction,
    Gesture,
    identify,
    travel_s,
)


def spread(p: Pose) -> float:
    return p.antennas[1] - p.antennas[0]


def test_unoccupied_the_head_hangs_low_and_the_antennas_stay_down_and_still() -> None:
    asleep = [pose(Behavior.IDLE, t / 10) for t in range(100)]
    assert min(p.pitch for p in asleep) > 8 and max(p.z for p in asleep) < 0, "head lowered"
    assert {p.antennas for p in asleep} == {asleep[0].antennas} and spread(asleep[0]) < 0, "antennas down, still"


def test_engaged_the_head_is_up_and_the_antennas_raised() -> None:
    awake = [pose(Behavior.IDLE, t / 10, engaged=True) for t in range(100)]
    asleep = pose(Behavior.IDLE, 0.0)
    assert all(p.pitch < 0 and spread(p) > 0.8 for p in awake)
    assert min(p.z for p in awake) > asleep.z + 3


def test_becoming_engaged_flicks_the_antennas_up_whatever_the_attitude_then_settles() -> None:
    for behavior in (Behavior.IDLE, Behavior.LISTENING):
        settled = pose(behavior, 1.0, engaged=True)
        flick = pose(behavior, 1.0, engaged=True, engaged_age=PERK_S / 2)
        assert spread(flick) > spread(settled) + 0.6
        assert (flick.roll, flick.pitch, flick.yaw, flick.z) == (settled.roll, settled.pitch, settled.yaw, settled.z)
        assert pose(behavior, 1.0, engaged=True, engaged_age=PERK_S) == settled


def test_an_attitude_shows_engaged_or_not_and_speaking_nods_on_each_word() -> None:
    for behavior in (Behavior.LISTENING, Behavior.THINKING, Behavior.SPEAKING):
        assert len({pose(behavior, 1.0, engaged=e) for e in (False, True)}) == 1, "Nestor speaks to an idle robot too"

    calm = pose(Behavior.SPEAKING, 1.0)
    nod = pose(Behavior.SPEAKING, 1.0, beat_age=BEAT_S / 2)
    assert nod.pitch - calm.pitch > 3
    assert pose(Behavior.SPEAKING, 1.0, beat_age=BEAT_S * 2) == calm


def test_listening_leans_in_and_thinking_looks_away() -> None:
    listening, thinking = pose(Behavior.LISTENING, 1.0), pose(Behavior.THINKING, 1.0)
    assert listening.pitch < 0 and spread(listening) > spread(pose(Behavior.IDLE, 1.0))
    assert thinking.roll > 5


def test_a_laugh_lifts_the_antennas_then_fades_back() -> None:
    base = pose(Behavior.SPEAKING, 2.0)
    laughing = pose(Behavior.SPEAKING, 2.0, expression=Expression.JOY, expression_age=EXPRESSION_S / 2)
    done = pose(Behavior.SPEAKING, 2.0, expression=Expression.JOY, expression_age=EXPRESSION_S + 0.1)
    assert spread(laughing) > spread(base) + 0.6
    assert done == base


def test_each_expression_has_its_own_gesture() -> None:
    gestures = {pose(Behavior.IDLE, 0.0, expression=e, expression_age=EXPRESSION_S / 2) for e in Expression}
    assert len(gestures) == len(Expression)


def test_no_combination_leaves_the_motion_limits() -> None:
    for behavior in Behavior:
        for engaged in (False, True):
            for expression, gesture, glance in itertools.product([None, *Expression], [None, *Gesture], Direction):
                for i in range(40):
                    p = pose(behavior, i * 0.37, engaged=engaged, engaged_age=i * 0.02, expression=expression,
                             expression_age=i * 0.04, beat_age=(i % 10) * 0.03, gesture=gesture,
                             gesture_age=i * 0.05, glance=glance, glance_age=i * 0.08, gaze=(15, -15))  # fmt: skip
                    assert max(abs(p.roll), abs(p.pitch), abs(p.yaw)) <= LIMITS.angle_deg
                    assert abs(p.z) <= LIMITS.z_mm and all(abs(a) <= LIMITS.antenna_rad for a in p.antennas)


def test_clamping_holds_any_pose_within_limits_and_drops_nonsense() -> None:
    wild = Pose(roll=90, pitch=-90, yaw=float("nan"), z=50, antennas=(-3.0, float("inf")))
    assert wild.clamped(Limits(angle_deg=10, z_mm=5, antenna_rad=0.5)) == Pose(10, -10, 0.0, 5, (-0.5, 0.0))


def test_identifying_wiggles_only_the_antennas_widely_then_stops() -> None:
    base = pose(Behavior.LISTENING, 1.0)
    wiggle = [identify(base, i * IDENTIFY_S / 40) for i in range(40)]
    assert all((p.roll, p.pitch, p.yaw, p.z) == (base.roll, base.pitch, base.yaw, base.z) for p in wiggle), "head still"
    assert max(spread(p) for p in wiggle) - min(spread(p) for p in wiggle) > 1.5, "visible from across the room"
    assert identify(base, IDENTIFY_S) == base and identify(base, -0.1) == base


def test_identifying_never_leaves_the_motion_limits() -> None:
    for start in (REST, *(pose(b, 0.3, expression=e, expression_age=0.5) for b in Behavior for e in Expression)):
        for i in range(60):
            assert all(abs(a) <= LIMITS.antenna_rad for a in identify(start, i * 0.033).antennas)


def test_a_nod_dips_the_head_and_a_shake_turns_it_then_the_attitude_comes_back() -> None:
    base = pose(Behavior.LISTENING, 1.0, engaged=True)

    def during(gesture: Gesture) -> list[Pose]:
        return [pose(Behavior.LISTENING, 1.0, engaged=True, gesture=gesture, gesture_age=i * gesture.duration / 40)
                for i in range(40)]  # fmt: skip

    nod, shake = during(Gesture.NOD), during(Gesture.SHAKE)
    assert all((p.roll, p.yaw, p.z, p.antennas) == (base.roll, base.yaw, base.z, base.antennas) for p in nod)
    assert max(p.pitch for p in nod) - base.pitch > 6, "the head dips"
    assert all((p.roll, p.pitch, p.z, p.antennas) == (base.roll, base.pitch, base.z, base.antennas) for p in shake)
    assert max(p.yaw for p in shake) - base.yaw > 6 and min(p.yaw for p in shake) - base.yaw < -6, "both sides"
    for gesture in Gesture:
        assert pose(Behavior.LISTENING, 1.0, engaged=True, gesture=gesture, gesture_age=gesture.duration) == base


def test_a_glance_turns_the_head_toward_its_own_side_in_place_of_the_gaze_then_back() -> None:
    def looking(direction: Direction, age: float) -> Pose:
        return pose(Behavior.IDLE, 0.0, engaged=True, glance=direction, glance_age=age, gaze=(10, 0))

    middle = GLANCE_S / 2
    assert looking(Direction.LEFT, middle).yaw > 15 and looking(Direction.RIGHT, middle).yaw < -15
    assert looking(Direction.UP, middle).pitch < looking(Direction.DOWN, middle).pitch
    assert abs(looking(Direction.AHEAD, middle).yaw) < 1, "ahead whatever it looked at"
    assert looking(Direction.RIGHT, GLANCE_S + 0.5) == pose(Behavior.IDLE, 0.0, engaged=True, gaze=(10, 0)), (
        "the gaze again"
    )


def test_gestures_and_glances_are_drawn_within_the_motors_speed_whatever_the_attitude_and_gaze() -> None:
    frame = 1 / RATE_HZ
    for behavior, gaze, shown in itertools.product(
        (Behavior.IDLE, Behavior.SPEAKING, Behavior.THINKING), ((0, 0), (-20, -20), (20, 20)), [*Gesture, *Direction]
    ):
        if isinstance(shown, Gesture):
            frames = [pose(behavior, 1.0 + i * frame, engaged=True, gaze=gaze, gesture=shown, gesture_age=i * frame)
                      for i in range(int(shown.duration * RATE_HZ) + 2)]  # fmt: skip
        else:
            frames = [pose(behavior, 1.0 + i * frame, engaged=True, gaze=gaze, glance=shown, glance_age=i * frame)
                      for i in range(int(GLANCE_S * RATE_HZ) + 2)]  # fmt: skip
        assert all(travel_s(a, b) <= frame for a, b in itertools.pairwise(frames)), (behavior, gaze, shown)
