import itertools
import math

from nestor_satellite import Behavior, Expression

from nestor_reachy import Limits, Pose
from nestor_reachy.motion import Follower, Joiner
from nestor_reachy.pose import (
    ASLEEP,
    CLIP_HZ,
    EXPRESSIONS,
    FULL,
    GESTURES,
    GLANCE,
    IDENTIFY,
    LOUDNESS_RATE,
    RATE_HZ,
    REST,
    ZERO,
    Clip,
    Gesture,
    attitude,
    base,
    recorded,
    sway,
)

from .doubles import peak_speeds, spread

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


def test_every_move_goes_from_still_back_to_still() -> None:
    for name, clip in MOVES_SHOWN.items():
        assert clip.samples[0] == clip.samples[-1] == ZERO, name
        assert clip.at(-0.1) == clip.at(clip.duration) == ZERO


def test_its_gestures_go_at_a_lively_pace_without_a_twitch() -> None:
    """Each stroke of a gesture as quick as the SDK's own on average (20° in 0.2 s), none in less than 0.15 s."""
    nod = GESTURES[Gesture.NOD]
    assert nod.duration < 1.0, "two dips within a second"
    peak = peak_speeds(nod.samples, 1 / CLIP_HZ).angle_deg_s
    assert 40 < peak < 1.875 * 100 + 1, "a stroke of 6° stretched to 0.15 s: brisk, not a jolt"


def test_no_move_needs_the_safety_layer_to_join_or_slow_it_whatever_it_goes_with() -> None:
    """The stance moving to its farthest, an attitude, the voice's sway changing as fast as it may, and a move: frame
    after frame, the sum is never taken for a jump nor goes faster than the motors can, `SafeRobot` sends it as is."""
    dt = 1 / RATE_HZ
    for (name, clip), behavior in itertools.product(MOVES_SHOWN.items(), Behavior):
        follower, joiner = Follower(base(ASLEEP)), Joiner(base(ASLEEP))
        for i in range(int((clip.duration + 1) * RATE_HZ)):
            t = i * dt
            loudness = abs(((t * LOUDNESS_RATE) % 2) - 1)  # up and down at its fastest
            slow = follower.step(base(FULL) + attitude(behavior, t, FULL) + Pose(yaw=20, pitch=-20), dt)
            frame = slow + sway(loudness, t) + clip.at(t)
            assert joiner.step(frame, dt) == frame, (name, behavior, t)


def test_a_nod_dips_a_shake_turns_both_ways_and_each_moves_the_antennas_too() -> None:
    def extent(clip: Clip, axis: str) -> tuple[float, float]:
        values = [getattr(p, axis) for p in clip.samples]
        return min(values), max(values)

    nod, shake = GESTURES[Gesture.NOD], GESTURES[Gesture.SHAKE]
    assert extent(nod, "pitch")[1] > 5 and extent(nod, "yaw") == (0, 0)
    assert extent(shake, "yaw")[0] < -4 and extent(shake, "yaw")[1] > 4 and extent(shake, "pitch") == (0, 0)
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
    """A recording: the head rolling, the antennas flapping, from a pose that is not zero."""
    start = Pose(pitch=-3, z=12, antennas=(-0.2, 0.3))
    return [start + Pose(roll=amplitude * math.sin(2 * math.pi * hz * k / rate),
                         antennas=(0.8 * math.sin(2 * math.pi * hz * k / rate), 0.0))
            for k in range(int(seconds * rate))]  # fmt: skip


def test_a_recording_within_reach_plays_as_recorded_then_back_to_still() -> None:
    clip = recorded(recording(amplitude=12, hz=2.0), 100)  # 150°/s at its quickest: as it was recorded
    assert clip is not None
    assert clip.samples[0] == clip.samples[-1] == ZERO, "from and back to the pose it plays over"
    for k in range(0, 100, 7):  # every 0.14 s of the recording, unchanged
        assert abs(clip.at(k / CLIP_HZ).roll - 12 * math.sin(2 * math.pi * 2.0 * k / CLIP_HZ)) < 0.5
    assert peak_speeds(clip.samples, 1 / CLIP_HZ).angle_deg_s > 140, "not slowed down"
    assert clip.duration >= 2.0


def test_a_recording_beyond_the_robots_limits_is_left_out() -> None:
    assert recorded(recording(amplitude=45, hz=0.5), 100) is None, "clamped, it would not be what was recorded"
    assert recorded([Pose()], 100) is None


def test_clamping_holds_any_pose_within_limits_and_drops_nonsense() -> None:
    wild = Pose(roll=90, pitch=-90, yaw=float("nan"), z=50, antennas=(1.5, float("inf")), x=-40, y=10)
    limits = Limits(tilt_deg=10, yaw_deg=30, shift_mm=20, z_mm=(-30, 5), antenna_raised_rad=3, antenna_hanging_rad=0.5)
    assert wild.clamped(limits) == Pose(10, -10, 0.0, 5, (0.5, 0.0), x=-20, y=10)
    raised = Pose(antennas=(-2.9, 2.9), yaw=-50)
    assert raised.clamped(limits) == Pose(antennas=(-2.9, 2.9), yaw=-30), "raised further than they hang forward"
