import itertools
import math

from nestor_satellite import Behavior, Expression

from nestor_reachy import LIMITS, SPEEDS, Limits, Pose
from nestor_reachy.motion import Follower
from nestor_reachy.pose import (
    ASLEEP,
    CLIP_HZ,
    EXPRESSIONS,
    FIT_REACH,
    FULL,
    GESTURES,
    GLANCE,
    IDENTIFY,
    LOUDNESS_RATE,
    MOVES,
    REST,
    ZERO,
    Clip,
    Gesture,
    attitude,
    base,
    fitted,
    peak_speeds,
    sway,
    within,
)

from .doubles import spread

MOVES_SHOWN = {**GESTURES, **EXPRESSIONS, "identify": IDENTIFY}


def test_asleep_the_head_hangs_low_at_a_glance_it_barely_lifts_in_a_conversation_it_is_up() -> None:
    asleep, glance, full = base(ASLEEP), base(GLANCE), base(FULL)
    assert asleep == REST and asleep.pitch > 8 and spread(asleep) < 0, "lowered, the antennas hanging"
    assert 0 < asleep.pitch - glance.pitch < (asleep.pitch - full.pitch) / 2, "a glance barely lifts the head"
    assert spread(glance) == spread(full) > 0.8, "the antennas up at once"
    assert full.pitch < 0 and full.z > asleep.z + 5


def test_each_attitude_shows_more_as_the_head_rises() -> None:
    listening, thinking = attitude(Behavior.LISTENING, 1.0, FULL), attitude(Behavior.THINKING, 1.0, FULL)
    assert listening.pitch < 0 and listening.roll > 0 and spread(listening) > 0, "leaning in, antennas open"
    assert thinking.roll > 5
    glancing = attitude(Behavior.THINKING, 1.0, GLANCE)
    assert abs(glancing.roll) < abs(thinking.roll) / 2, "at a glance, the head hardly takes the attitude"
    assert attitude(Behavior.THINKING, 1.0, ASLEEP).roll == 0


def test_every_move_goes_from_still_back_to_still_within_its_speeds() -> None:
    for name, clip in MOVES_SHOWN.items():
        assert clip.samples[0] == clip.samples[-1] == ZERO, name
        assert within(peak_speeds(clip.samples, 1 / CLIP_HZ), MOVES), name
        assert clip.at(-0.1) == clip.at(clip.duration) == ZERO


def test_no_move_needs_the_safety_layer_to_slow_it_down_whatever_it_goes_with() -> None:
    """The stance moving to its farthest, an attitude, the voice's sway changing as fast as it may, and a move: the
    sum never goes faster than `SPEEDS`, which `SafeRobot` would otherwise crush."""
    dt = 1 / 200
    for (name, clip), behavior in itertools.product(MOVES_SHOWN.items(), Behavior):
        follower = Follower(base(ASLEEP))
        poses = []
        for i in range(int((clip.duration + 1) * 200)):
            t = i * dt
            loudness = abs(((t * LOUDNESS_RATE) % 2) - 1)  # up and down at its fastest
            slow = follower.step(base(FULL) + attitude(behavior, t, FULL) + Pose(yaw=20, pitch=-20), dt)
            poses.append(slow + sway(loudness, t) + clip.at(t))
        assert within(peak_speeds(poses, dt), SPEEDS), (name, behavior)


def test_a_nod_dips_a_shake_turns_both_ways_a_tilt_leans_and_each_moves_the_antennas_too() -> None:
    def extent(clip: Clip, axis: str) -> tuple[float, float]:
        values = [getattr(p, axis) for p in clip.samples]
        return min(values), max(values)

    nod, shake, tilt = GESTURES[Gesture.NOD], GESTURES[Gesture.SHAKE], GESTURES[Gesture.TILT]
    assert extent(nod, "pitch")[1] > 5 and extent(nod, "yaw") == (0, 0)
    assert extent(shake, "yaw")[0] < -4 and extent(shake, "yaw")[1] > 4 and extent(shake, "pitch") == (0, 0)
    assert extent(tilt, "roll")[1] > 6
    for gesture, clip in GESTURES.items():
        assert max(abs(a) for p in clip.samples for a in p.antennas) > 0.15, f"{gesture}: shown with the head off"
    assert {p.antennas for p in IDENTIFY.samples} != {(0, 0)}
    assert all((p.roll, p.pitch, p.yaw, p.z) == (0, 0, 0, 0) for p in IDENTIFY.samples), "the antennas alone"


def test_each_expression_has_its_own_move() -> None:
    assert len({clip.samples for clip in EXPRESSIONS.values()}) == len(Expression)


def test_the_head_sways_with_the_voice_and_is_still_in_silence() -> None:
    assert {sway(0.0, i / 10) for i in range(50)} == {ZERO}
    loud = [sway(1.0, i / 10) for i in range(50)]
    assert max(p.pitch for p in loud) - min(p.pitch for p in loud) > 1
    assert max(p.yaw for p in loud) - min(p.yaw for p in loud) > 1


def recording(amplitude: float, hz: float, seconds: float = 2.0, rate: float = 100) -> list[Pose]:
    """A hand-guided recording: the head rolling, the antennas flapping, from a pose that is not zero, with jitter."""
    start = Pose(pitch=-3, z=12, antennas=(-0.2, 0.3))
    return [start + Pose(roll=amplitude * math.sin(2 * math.pi * hz * k / rate) + 0.3 * (-1) ** k,
                         antennas=(2.5 * math.sin(2 * math.pi * hz * k / rate), 0.0))
            for k in range(int(seconds * rate))]  # fmt: skip


def test_a_recording_that_fits_plays_as_recorded_scaled_into_the_limits_and_back_to_still() -> None:
    clip = fitted(recording(amplitude=7, hz=0.5), 100)
    assert clip is not None
    assert clip.samples[0] == clip.samples[-1] == ZERO, "from and back to the pose it plays over"
    assert within(peak_speeds(clip.samples, 1 / CLIP_HZ), MOVES)
    assert max(abs(a) for p in clip.samples for a in p.antennas) <= FIT_REACH.antenna_rad + 1e-9
    rolls = [p.roll for p in clip.samples]
    assert 6.5 < max(rolls) <= 7.3 and min(rolls) < -6.5, "slow enough: its turns are kept whole"
    assert clip.duration >= 2.0


def test_a_recording_too_fast_for_the_limits_is_left_out() -> None:
    scaled = fitted(recording(amplitude=14, hz=0.4), 100)
    assert scaled is not None and 8 < max(p.roll for p in scaled.samples) < 12, "scaled down a little"
    assert fitted(recording(amplitude=20, hz=1.5), 100) is None, "it would show little of what was recorded"
    assert fitted([Pose()], 100) is None


def test_clamping_holds_any_pose_within_limits_and_drops_nonsense() -> None:
    wild = Pose(roll=90, pitch=-90, yaw=float("nan"), z=50, antennas=(-3.0, float("inf")))
    assert wild.clamped(Limits(angle_deg=10, z_mm=5, antenna_rad=0.5)) == Pose(10, -10, 0.0, 5, (-0.5, 0.0))
    assert all(abs(a) <= LIMITS.antenna_rad for p in IDENTIFY.samples for a in (REST + p).clamped().antennas)
