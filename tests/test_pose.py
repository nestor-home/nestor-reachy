from nestor_satellite import Behavior, Expression, Waking

from nestor_reachy import LIMITS, REST, Limits, Pose, pose
from nestor_reachy.pose import BEAT_S, EXPRESSION_S, IDENTIFY_S, PERK_S, identify


def spread(p: Pose) -> float:
    return p.antennas[1] - p.antennas[0]


def test_asleep_the_head_hangs_low_and_the_antennas_stay_down_and_still() -> None:
    asleep = [pose(Behavior.IDLE, t / 10, waking=Waking.ASLEEP) for t in range(100)]
    assert min(p.pitch for p in asleep) > 8 and max(p.z for p in asleep) < 0, "head lowered"
    assert {p.antennas for p in asleep} == {asleep[0].antennas} and spread(asleep[0]) < 0, "antennas down, still"


def test_awake_the_head_is_up_and_the_antennas_raised() -> None:
    awake = [pose(Behavior.IDLE, t / 10, waking=Waking.AWAKE) for t in range(100)]
    asleep = pose(Behavior.IDLE, 0.0, waking=Waking.ASLEEP)
    assert all(p.pitch < 0 and spread(p) > 0.8 for p in awake)
    assert min(p.z for p in awake) > asleep.z + 3


def test_waking_flicks_the_antennas_up_whatever_the_attitude_then_settles() -> None:
    for behavior in (Behavior.IDLE, Behavior.LISTENING):
        settled = pose(behavior, 1.0, waking=Waking.AWAKE)
        flick = pose(behavior, 1.0, waking=Waking.AWAKE, woke_age=PERK_S / 2)
        assert spread(flick) > spread(settled) + 0.6
        assert (flick.roll, flick.pitch, flick.yaw, flick.z) == (settled.roll, settled.pitch, settled.yaw, settled.z)
        assert pose(behavior, 1.0, waking=Waking.AWAKE, woke_age=PERK_S) == settled


def test_muted_it_holds_a_still_pose_of_its_own() -> None:
    muted = {pose(Behavior.IDLE, t / 10, waking=Waking.MUTED) for t in range(100)}
    assert len(muted) == 1, "not a single motion"
    others = {pose(Behavior.IDLE, 0.0, waking=w) for w in (Waking.ASLEEP, Waking.AWAKE)}
    assert not muted & others


def test_an_attitude_shows_whatever_the_microphone_and_speaking_nods_on_each_word() -> None:
    for behavior in (Behavior.LISTENING, Behavior.THINKING, Behavior.SPEAKING):
        assert len({pose(behavior, 1.0, waking=w) for w in Waking}) == 1, "Nestor speaks to a sleeping robot too"

    calm = pose(Behavior.SPEAKING, 1.0)
    nod = pose(Behavior.SPEAKING, 1.0, beat_age=BEAT_S / 2)
    assert nod.pitch - calm.pitch > 3
    assert pose(Behavior.SPEAKING, 1.0, beat_age=BEAT_S * 2) == calm


def test_listening_leans_in_and_thinking_looks_away() -> None:
    listening, thinking = pose(Behavior.LISTENING, 1.0), pose(Behavior.THINKING, 1.0)
    assert listening.pitch < 0 and spread(listening) > spread(pose(Behavior.IDLE, 1.0, waking=Waking.ASLEEP))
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
        for waking in Waking:
            for expression in [None, *Expression]:
                for i in range(40):
                    p = pose(behavior, i * 0.37, waking=waking, woke_age=i * 0.02, expression=expression,
                             expression_age=i * 0.04, beat_age=(i % 10) * 0.03)  # fmt: skip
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
