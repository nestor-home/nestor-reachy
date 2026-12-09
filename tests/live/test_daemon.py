"""The robot follows the intents under the motor safety policy (pytest -m live, with a Reachy Mini daemon running:
the robot's, or the SDK's simulator, `reachy-mini-daemon --sim --headless`).

It reads the robot back through a second client: these are the motors moving, not our intents. The simulator ignores
torque: there, P4 shows as the absence of motion, P3 and P5 as the head lying down.
"""

import asyncio
import itertools
import math
import time
from collections.abc import AsyncIterator
from typing import Any

import pytest
from nestor_satellite import Behavior, Expression, Use

from nestor_reachy import SPEEDS, Animator, SafeRobot, connect, pose
from nestor_reachy.pose import EXPRESSION_S, REST_ANTENNAS

pytestmark = pytest.mark.live


@pytest.fixture
async def daemon() -> AsyncIterator[tuple[SafeRobot, Any]]:
    """The driver's robot, and a second client of the daemon that reads the motors back (closed after the
    test, pass or fail: an open client keeps the test process alive)."""
    reachy = await connect()
    if reachy is None:
        pytest.skip("no Reachy Mini daemon running")
    robot = reachy.robot
    from reachy_mini import ReachyMini

    reader = await asyncio.to_thread(ReachyMini, connection_mode="localhost_only", spawn_daemon=False,
                                     media_backend="no_media", automatic_body_yaw=False, timeout=5)  # fmt: skip
    try:
        yield robot, reader
    finally:
        await asyncio.to_thread(reader.__exit__, None, None, None)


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


async def test_the_reachy_follows_the_intents(daemon: tuple[SafeRobot, Any]) -> None:
    robot, mini = daemon
    animator = Animator(robot)
    animator.connected(True)
    animator.engaged(frozenset({Use.VOICE}))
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


async def test_the_robot_starts_softly_wakes_within_its_speed_limit_and_lies_down_when_closed(
    daemon: tuple[SafeRobot, Any],
) -> None:
    robot, mini = daemon
    try:
        await robot.start()  # P2
        tilt, _, _ = await read(mini)
        assert tilt < 2, "at rest after the soft start"

        asleep, awake = (pose(Behavior.IDLE, 0.0, engaged=e) for e in (False, True))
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

        lying, samples = asyncio.create_task(robot.rest()), []  # P3, as closing does before releasing the connection
        while not lying.done():
            samples.append((time.monotonic(), *await read(mini)))
            await asyncio.sleep(1 / 30)
        await lying
        tilt, height, antennas = await read(mini)
    finally:
        await robot.close()
    assert tilt > 20 and height < -20 and antennas > 5, "lying on the body, antennas folded"
    # Over 5 frames, as a single reading lands late or early. A fall in a flat 2 s reads 45 to 50 mm/s here.
    falls = [abs(b[2] - a[2]) / (b[0] - a[0]) for a, b in zip(samples, samples[5:], strict=False)]
    assert max(falls) < SPEEDS.z_mm_s * 1.4, f"the head went down at {max(falls):.0f} mm/s"


async def test_asleep_for_a_while_the_robot_lies_down_then_rises_when_woken_and_a_halt_freezes_it(
    daemon: tuple[SafeRobot, Any],
) -> None:
    robot, mini = daemon
    animator = Animator(robot, sleep_after_s=1.0)  # P5, shortened
    animator.connected(True)
    await animator.start()
    try:
        await sample(mini, 7.5, animator)  # soft start, a second asleep, lying down
        tilt, height, _ = await read(mini)
        assert tilt > 20 and height < -20, "lying on the body"

        animator.engaged(frozenset({Use.VOICE}))
        await sample(mini, 4.0, animator)
        tilt, _, spread = await read(mini)
        assert tilt < 8 and spread > 0.8, "up again, antennas raised"

        robot.halt()  # P4: the simulator has no torque to cut, so it shows as no new target
        animator.behavior(Behavior.SPEAKING)
        animator.expression(Expression.JOY, 1.0)
        later = await sample(mini, 2.0, animator, beat_every_s=0.3)
        tilts, spreads = [s[1] for s in later], [s[3] for s in later]
        assert max(tilts) - min(tilts) < 1 and max(spreads) - min(spreads) < 0.05, "neither speaking nor laughing"
    finally:
        await animator.close()


async def test_with_a_camera_the_daemon_serves_the_heads_images() -> None:
    reachy = await connect(camera=True)
    if reachy is None:
        pytest.skip("no Reachy Mini daemon running")
    try:
        if reachy.camera is None:
            pytest.skip("this daemon serves no image (a headless simulator renders none)")
        frame = await reachy.camera.read()
        assert frame.width > 0 and frame.height > 0
    finally:
        await reachy.robot.close()
