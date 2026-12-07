"""The body shows where the microphone stands: asleep, woken, muted."""

from pathlib import Path

from nestor_satellite import Behavior, SilenceSource, Waking

from nestor_reachy import Animator, ReachySatellite, SafeRobot, pose

from .doubles import Clock, RecordingRobot


def linked(clock: Clock) -> Animator:
    animator = Animator(SafeRobot(RecordingRobot()), clock=clock)
    animator.connected(True)
    return animator


def test_it_lifts_its_head_the_moment_it_wakes_and_lowers_it_when_put_back_to_sleep() -> None:
    clock = Clock()
    animator = linked(clock)
    assert animator.target().pitch > 8, "asleep once welcomed"
    animator.waking(Waking.AWAKE)
    assert animator.target().pitch < 0, "head up on the very next frame"
    clock.now += 0.1
    assert animator.target() != pose(Behavior.IDLE, clock.now, waking=Waking.AWAKE), "the antennas flick up"
    animator.waking(Waking.ASLEEP)
    assert animator.target() == pose(Behavior.IDLE, clock.now, waking=Waking.ASLEEP)


def test_put_to_sleep_it_stops_listening_but_a_voice_goes_on_speaking() -> None:
    clock = Clock()
    animator = linked(clock)
    animator.waking(Waking.AWAKE)
    animator.behavior(Behavior.LISTENING)
    animator.waking(Waking.ASLEEP)
    assert animator.target() == pose(Behavior.IDLE, clock.now, waking=Waking.ASLEEP)

    animator.behavior(Behavior.SPEAKING)
    animator.waking(Waking.MUTED)
    assert animator.target() == pose(Behavior.SPEAKING, clock.now, waking=Waking.MUTED)


def test_muting_the_satellite_shows_on_the_robot(tmp_path: Path) -> None:
    robot = SafeRobot(RecordingRobot())
    reachy = ReachySatellite("http://nestor.local:8471", "salon", robot=robot, tokens=tmp_path / "t.json",
                             source=SilenceSource(), environ={})  # fmt: skip
    assert reachy.animator is not None
    reachy.animator.connected(True)
    reachy.satellite.mute()
    assert reachy.animator.target() == pose(Behavior.IDLE, 0.0, waking=Waking.MUTED), "a still pose, at any time"
    reachy.satellite.unmute()
    asleep = reachy.animator.target()
    assert asleep.pitch > 8 and asleep.antennas == pose(Behavior.IDLE, 0.0, waking=Waking.ASLEEP).antennas
