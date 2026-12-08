"""The body shows where the microphone stands: asleep or woken."""

from nestor_satellite import Behavior, Waking

from nestor_reachy import pose

from .doubles import Clock, linked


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
    assert animator.target() == pose(Behavior.SPEAKING, clock.now, waking=Waking.ASLEEP)
