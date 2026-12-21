import itertools
import math
import struct

from nestor_reachy import Pose
from nestor_reachy.motion import HEARD_AFTER_S, Follower, Loudness
from nestor_reachy.pose import LOUDNESS_RATE, SLOW

from .doubles import peak_speeds, within

DT = 1 / 30


def test_a_goal_that_jumps_becomes_a_smooth_motion_under_its_speeds_that_settles_without_overshoot() -> None:
    start = Pose(pitch=14, antennas=(0.4, -0.4))
    follower = Follower(start)
    goal = Pose(pitch=-4, yaw=20, z=3, antennas=(-0.5, 0.5))
    poses = [start] + [follower.step(goal, DT) for _ in range(120)]
    assert within(peak_speeds(poses, DT), SLOW)
    pitches = [p.pitch for p in poses]
    assert all(b <= a for a, b in itertools.pairwise(pitches)), "no overshoot"
    first = [abs(b - a) for a, b in itertools.pairwise(pitches[:7])]
    assert first == sorted(first) and first[0] < first[-1] / 2, "it gathers speed instead of jumping"
    assert abs(poses[-1].pitch - goal.pitch) < 0.1 and abs(poses[-1].yaw - goal.yaw) < 0.1, "it gets there"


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
