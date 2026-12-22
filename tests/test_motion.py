import itertools
import math
import struct

from nestor_reachy import Pose
from nestor_reachy.motion import HEARD_AFTER_S, JOIN_S, Follower, Joiner, Loudness
from nestor_reachy.pose import CEILING, FOLLOW_PACE, LOUDNESS_RATE

from .doubles import peak_speeds, within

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

    quick = [Pose(yaw=15 * swing(k * DT), antennas=(0.5 * swing(k * DT), 0.0)) for k in range(60)]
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


def pcm(level: float, seconds: float, rate: int = 16000) -> bytes:
    n = int(seconds * rate)
    return struct.pack(f"<{n}h", *(int(level * 32767 * math.sin(2 * math.pi * 220 * i / rate)) for i in range(n)))


def test_the_voices_loudness_is_followed_as_heard_never_faster_than_its_rate() -> None:
    loudness = Loudness()
    assert loudness.at(0.0) == 0.0
    loudness.played(pcm(0.5, 0.6), 16000, 0.0)
    loudness.played(pcm(0.5, 0.6), 16000, 0.0)  # written at once, heard one after the other
    assert loudness.at(HEARD_AFTER_S - 0.01) == 0.0, "not heard yet"
    levels = [loudness.at(HEARD_AFTER_S + i * DT) for i in range(1, 40)]
    assert all(abs(b - a) <= LOUDNESS_RATE * DT + 1e-9 for a, b in itertools.pairwise(levels))
    assert levels[20] == 1.0, "a loud voice, still heard 0.7 s on"
    assert loudness.at(HEARD_AFTER_S + 1.2 + 1.0) == 0.0, "silent once it has been heard"


def test_silence_and_a_whisper_barely_move_it() -> None:
    loudness = Loudness()
    loudness.played(bytes(3200), 16000, 0.0)
    loudness.played(pcm(0.001, 0.2), 16000, 0.0)
    assert max(loudness.at(i * DT) for i in range(20)) == 0.0


def test_however_quick_the_frames_nothing_is_sent_faster_than_the_motors_can() -> None:
    joiner, dt = Joiner(Pose()), 1 / 1000
    sent = [joiner.step(Pose(yaw=5.0 * k, antennas=(0.3 * k, 0.0)), dt) for k in range(1, 40)]
    assert within(peak_speeds([Pose(), *sent], dt), CEILING)
