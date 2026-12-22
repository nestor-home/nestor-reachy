import itertools
import math

from nestor_reachy import Pose
from nestor_reachy.motion import HEARD_AFTER_S, JOIN_S, SPEAKER_HOLDS_S, Follower, Joiner, Loudness
from nestor_reachy.pose import CEILING, FOLLOW_PACE, LIMITS, LOUDNESS_RATE

from .doubles import peak_speeds, tone, within

DT = 1 / 30


def test_a_goal_that_jumps_becomes_a_smooth_motion_under_its_speeds_that_settles_without_overshoot() -> None:
    start = Pose(pitch=14, antennas=(0.4, -0.4))
    follower = Follower(start)
    goal = Pose(pitch=-4, yaw=20, z=3, antennas=(-0.5, 0.5))
    poses = [start] + [follower.step(goal, DT) for _ in range(120)]
    assert within(peak_speeds(poses, DT), FOLLOW_PACE)
    pitches = [p.pitch for p in poses]
    assert all(b <= a for a, b in itertools.pairwise(pitches)), "no overshoot"
    first = [abs(b - a) for a, b in itertools.pairwise(pitches[:7])]
    assert first == sorted(first) and first[0] < first[-1] / 2, "it gathers speed instead of jumping"
    assert abs(poses[-1].pitch - goal.pitch) < 0.1 and abs(poses[-1].yaw - goal.yaw) < 0.1, "it gets there"


def test_a_target_the_motors_can_follow_is_sent_as_it_is() -> None:
    joiner = Joiner(Pose())

    def swing(t: float) -> float:  # from still, at 2 Hz: up to 190°/s for the head
        return 1 - math.cos(2 * math.pi * 2 * t)

    quick = [Pose(yaw=15 * swing(k * DT), antennas=(-0.5 * swing(k * DT), 0.0)) for k in range(60)]
    assert [joiner.step(p, DT) for p in quick] == quick, "nothing smoothed away, nothing slowed down"


def test_a_target_that_jumps_is_joined_smoothly_and_never_sent_as_a_jump() -> None:
    joiner = Joiner(Pose(pitch=10))
    joiner.step(Pose(pitch=10), DT)
    sent = [joiner.step(Pose(pitch=-10, yaw=8), DT) for _ in range(int(JOIN_S / DT) + 3)]
    steps = [abs(b.pitch - a.pitch) for a, b in itertools.pairwise([Pose(pitch=10), *sent])]
    assert steps[0] < 0.1, "not sent at once"
    assert max(steps) < 20 * 1.875 * DT / JOIN_S + 0.1, "joined in minimum jerk"
    assert within(peak_speeds([Pose(pitch=10), *sent], DT), CEILING)
    assert sent[-1] == Pose(pitch=-10, yaw=8), "then on the target"


def test_the_voices_loudness_is_followed_as_heard_never_faster_than_its_rate() -> None:
    loudness = Loudness()
    assert loudness.at(0.0) == 0.0
    loudness.played(tone(0.5, 0.25), 16000, 0.0)
    loudness.played(tone(0.5, 0.25), 16000, 0.0)  # written at once, heard one after the other
    assert loudness.at(HEARD_AFTER_S - 0.01) == 0.0, "not heard yet"
    levels = [loudness.at(HEARD_AFTER_S + i * DT) for i in range(1, 30)]
    assert all(abs(b - a) <= LOUDNESS_RATE * DT + 1e-9 for a, b in itertools.pairwise(levels))
    assert levels[11] == 1.0, "a loud voice, still heard 0.4 s on"
    assert loudness.at(HEARD_AFTER_S + 0.5 + 1.0) == 0.0, "silent once it has been heard"


def test_what_the_speaker_cannot_hold_is_never_heard_late() -> None:
    loudness = Loudness()
    for _ in range(50):  # a second of silence in a burst (a network stall), then the voice as it comes
        loudness.played(tone(0.0, 0.02), 16000, 0.0)
    loudness.played(tone(0.5, 0.2), 16000, 0.0)
    assert loudness.sounding(SPEAKER_HOLDS_S + HEARD_AFTER_S - 0.1), "the voice after the half second it holds"
    assert not loudness.sounding(SPEAKER_HOLDS_S + HEARD_AFTER_S + 0.05), "not a second later"
    loudness.played(tone(0.5, 3.0), 16000, 1.0)  # more at once than it holds: the start is dropped
    assert loudness.sounding(1.0 + HEARD_AFTER_S + 0.05)
    assert not loudness.sounding(1.0 + SPEAKER_HOLDS_S + HEARD_AFTER_S + 0.05), "it ends when the speaker does"


def test_silence_and_a_whisper_barely_move_it() -> None:
    loudness = Loudness()
    loudness.played(bytes(3200), 16000, 0.0)
    loudness.played(tone(0.001, 0.2), 16000, 0.0)
    assert max(loudness.at(i * DT) for i in range(20)) == 0.0


def test_however_quick_the_frames_nothing_is_sent_faster_than_the_motors_can() -> None:
    joiner, dt = Joiner(Pose()), 1 / 1000
    sent = [joiner.step(Pose(yaw=5.0 * k, antennas=(0.3 * k, 0.0)), dt) for k in range(1, 40)]
    assert within(peak_speeds([Pose(), *sent], dt), CEILING)


def test_a_joined_jump_never_takes_a_target_beyond_the_limits() -> None:
    hanging = LIMITS.antenna_hanging_rad
    joiner = Joiner(Pose(antennas=(hanging, 0.0)))
    sent = [joiner.step(Pose(), DT)]  # a jump away from the edge: its gap is taken up over `JOIN_S`
    sent += [joiner.step(Pose(antennas=(hanging * min(1.0, k / 5), 0.0)), DT) for k in range(1, 12)]  # back to it
    assert all(p == p.clamped() for p in sent), "the gap left to take up never pushes past the edge"
