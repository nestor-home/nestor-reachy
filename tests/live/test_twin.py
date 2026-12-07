"""The MuJoCo twin follows the intents under the motor safety policy (pytest -m live, with `nestor-reachy twin
--headless` running).

It reads the simulated robot back: these are the virtual motors moving, not our intents. The twin ignores torque
(its backend has no motors to turn off): P4 shows here as the absence of motion, P3 and P5 as the head lying down.
"""

import asyncio
import itertools
import math
import time
from typing import Any

import pytest
from nestor_satellite import Behavior, Expression, Waking

from nestor_reachy import SPEEDS, Animator, SafeRobot, connect, pose
from nestor_reachy.pose import EXPRESSION_S, REST_ANTENNAS

pytestmark = pytest.mark.live


async def twin() -> tuple[SafeRobot, Any]:
    """The driver's robot, and a second client of the daemon that reads the simulated motors back."""
    robot = await connect()
    if robot is None:
        pytest.skip("no simulated Reachy Mini daemon: run `nestor-reachy twin --headless`")
    from reachy_mini import ReachyMini

    reader = await asyncio.to_thread(ReachyMini, connection_mode="localhost_only", spawn_daemon=False,
                                     media_backend="no_media", automatic_body_yaw=False, timeout=5)  # fmt: skip
    return robot, reader


async def read(mini: Any) -> tuple[float, float, float]:
    """The head's tilt from upright (degrees), its height (mm), and the antennas' spread (rad)."""
    import numpy as np

    head = await asyncio.to_thread(mini.get_current_head_pose)
    antennas = await asyncio.to_thread(mini.get_present_antenna_joint_positions)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(head[:3, :3]) - 1) / 2))))
    return tilt, head[2, 3] * 1000, abs(antennas[1] - antennas[0])


async def sample(mini: Any, duration_s: float, animator: Animator, *, beat_every_s: float | None = None) -> list[Any]:
    samples, started, next_beat = [], time.monotonic(), 0.0
    while (t := time.monotonic() - started) < duration_s:
        animator.heartbeat()
        if beat_every_s and t >= next_beat:
            animator.beat()
            next_beat += beat_every_s
        samples.append((time.monotonic(), *await read(mini)))
        await asyncio.sleep(0.03)
    return samples


async def test_the_simulated_reachy_follows_the_intents() -> None:
    robot, mini = await twin()
    animator = Animator(robot)
    animator.connected(True)
    animator.waking(Waking.AWAKE)
    await animator.start()
    try:
        await sample(mini, 3.5, animator)  # the soft start, then up
        idle = await sample(mini, 1.5, animator)
        animator.behavior(Behavior.SPEAKING)
        speaking = await sample(mini, 2.0, animator, beat_every_s=0.3)
        animator.expression(Expression.JOY, 1.0)
        laughing = await sample(mini, EXPRESSION_S, animator)
    finally:
        await animator.close()

    def spread(values: list[float]) -> float:
        return max(values) - min(values)

    assert spread([s[1] for s in idle]) < 1.5, "the head fidgets while awake and idle"
    assert spread([s[1] for s in speaking]) > 2, "the head does not move while speaking"
    assert max(s[3] for s in laughing) > REST_ANTENNAS[1] - REST_ANTENNAS[0] + 0.8, "the antennas ignore the laugh"


async def test_the_twin_starts_softly_wakes_within_its_speed_limit_and_lies_down_when_closed() -> None:
    robot, mini = await twin()
    try:
        await robot.start()  # P2
        tilt, _, _ = await read(mini)
        assert tilt < 2, "at rest after the soft start"

        asleep, awake = (pose(Behavior.IDLE, 0.0, waking=w) for w in (Waking.ASLEEP, Waking.AWAKE))
        for _ in range(60):
            await robot.set_target(asleep)
            await asyncio.sleep(1 / 30)
        woke, samples = time.monotonic(), []
        while time.monotonic() - woke < 1.0:  # P1: the head comes up, never faster than the limit
            await robot.set_target(awake)
            samples.append((time.monotonic(), *await read(mini)))
            await asyncio.sleep(1 / 30)
        up = next(t for t, tilt, _, _ in samples if tilt < abs(awake.pitch) + 1.5) - woke
        speeds = [abs(b[1] - a[1]) / (b[0] - a[0]) for a, b in itertools.pairwise(samples) if b[0] > a[0]]
        assert up < 0.6, f"the head took {up:.2f} s to come up"
        assert max(speeds) < SPEEDS.angle_deg_s * 1.5, f"the head turned at {max(speeds):.0f}°/s"

        await robot.rest()  # P3, as closing does before releasing the connection
        tilt, height, antennas = await read(mini)
    finally:
        await robot.close()
    assert tilt > 20 and height < -20 and antennas > 5, "lying on the body, antennas folded"


async def test_asleep_for_a_while_the_twin_lies_down_then_rises_when_woken_and_a_halt_freezes_it() -> None:
    robot, mini = await twin()
    animator = Animator(robot, sleep_after_s=1.0)  # P5, shortened
    animator.connected(True)
    await animator.start()
    try:
        await sample(mini, 5.5, animator)  # soft start, a second asleep, lying down
        tilt, height, _ = await read(mini)
        assert tilt > 20 and height < -20, "lying on the body"

        animator.waking(Waking.AWAKE)
        await sample(mini, 4.0, animator)
        tilt, _, spread = await read(mini)
        assert tilt < 8 and spread > 0.8, "up again, antennas raised"

        robot.halt()  # P4: the twin has no torque to cut, so it shows as no new target
        animator.behavior(Behavior.SPEAKING)
        animator.expression(Expression.JOY, 1.0)
        later = await sample(mini, 2.0, animator, beat_every_s=0.3)
        tilts, spreads = [s[1] for s in later], [s[3] for s in later]
        assert max(tilts) - min(tilts) < 1 and max(spreads) - min(spreads) < 0.05, "neither speaking nor laughing"
    finally:
        await animator.close()
