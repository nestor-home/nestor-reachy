"""Connecting to a Reachy Mini, with the daemon and the SDK replaced."""

import math
import sys
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from nestor_reachy import REST, Pose, ReachyMiniRobot, SafeRobot, connect
from nestor_reachy.pose import SLEEP, travel_s
from nestor_reachy.robot import MIN_JERK_PEAK, SOFT_S, stop

SLEEP_HEAD = "the SDK's sleep pose"


def daemon(status: Any) -> httpx.MockTransport:
    return httpx.MockTransport(lambda _request: httpx.Response(200, json=status))


class FakeMini:
    def __init__(self, **options: Any) -> None:
        self.options = options
        self.calls: list[tuple[Any, ...]] = []
        self.exited = False
        self.gone = False  # the daemon gone: what closing calls (lie down, motors off, exit) raises
        self.pitch, self.z, self.antennas = SLEEP.pitch, SLEEP.z, list(SLEEP.antennas)  # as the SDK leaves it

    def _check(self) -> None:
        if self.gone:
            raise ConnectionError("gone")

    def get_current_head_pose(self) -> list[list[float]]:
        c, s = math.cos(math.radians(self.pitch)), math.sin(math.radians(self.pitch))
        return [[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, self.z / 1000], [0, 0, 0, 1]]

    def get_present_antenna_joint_positions(self) -> list[float]:
        return self.antennas

    def set_target(self, *, head: dict[str, Any], antennas: list[float]) -> None:
        self.calls.append(("set", head, antennas))

    def goto_target(self, *, head: Any, antennas: list[float], duration: float, body_yaw: float | None = 0.0) -> None:
        self._check()
        self.calls.append(("goto", head, antennas, duration, body_yaw))

    def enable_motors(self) -> None:
        self.calls.append(("torque", True))

    def disable_motors(self) -> None:
        self._check()
        self.calls.append(("torque", False))

    def __exit__(self, *exc: object) -> None:
        self._check()
        self.exited = True


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch) -> list[FakeMini]:
    made: list[FakeMini] = []

    def mini(**options: Any) -> FakeMini:
        if options.get("port") == 9999:
            raise ConnectionError("refused")
        made.append(FakeMini(**options))
        return made[-1]

    monkeypatch.setitem(sys.modules, "reachy_mini", SimpleNamespace(ReachyMini=mini))
    monkeypatch.setitem(sys.modules, "reachy_mini.utils", SimpleNamespace(create_head_pose=lambda **pose: pose))
    monkeypatch.setitem(
        sys.modules,
        "reachy_mini.reachy_mini",
        SimpleNamespace(SLEEP_HEAD_POSE=SLEEP_HEAD, SLEEP_ANTENNAS_JOINT_POSITIONS=list(SLEEP.antennas)),
    )
    return made


async def test_the_simulated_twin_is_driven_through_the_safety_policy(sdk: list[FakeMini]) -> None:
    robot = await connect("http://127.0.0.1:8000/", transport=daemon({"simulation_enabled": True}))
    assert isinstance(robot, SafeRobot)
    [mini] = sdk
    assert (mini.options["port"], mini.options["spawn_daemon"], mini.options["media_backend"]) == (
        8000,
        False,
        "no_media",
    ), "the robot's sound card stays free for the satellite"

    await robot.start()
    await robot.set_target(Pose(roll=99, antennas=(0.1, 0.2)))
    await robot.close()
    (on, start, target, lie_down, off) = mini.calls
    assert on == ("torque", True) and off == ("torque", False) and mini.exited
    rise = MIN_JERK_PEAK * travel_s(SLEEP, REST)
    assert start[0] == "goto" and start[1]["pitch"] == 0 and start[2] == list(REST.antennas)
    assert start[3] == pytest.approx(rise), "from where it lies, no faster than the speed limit"
    assert target[0] == "set" and 0 < target[1]["roll"] <= 20.0 and target[1]["degrees"] and target[1]["mm"]
    assert lie_down == ("goto", SLEEP_HEAD, list(SLEEP.antennas), SOFT_S, None)
    assert start[4] is None, "the body is never turned"


async def test_a_physical_robot_moves_only_with_explicit_consent(sdk: list[FakeMini]) -> None:
    physical = daemon({"simulation_enabled": False})
    assert await connect(transport=physical) is None
    assert not sdk
    assert isinstance(await connect(transport=physical, motors=True), SafeRobot)


async def test_without_a_daemon_there_is_no_body() -> None:
    assert await connect("http://127.0.0.1:9") is None
    assert await connect(transport=httpx.MockTransport(lambda _r: httpx.Response(200, text="<html>"))) is None


async def test_without_the_sdk_there_is_no_body(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "reachy_mini", None)
    assert await connect(transport=daemon({"simulation_enabled": True})) is None


async def test_a_robot_that_refuses_the_connection_gives_no_body(sdk: list[FakeMini]) -> None:
    assert await connect("http://127.0.0.1:9999", transport=daemon({"simulation_enabled": True})) is None


async def test_closing_a_lost_robot_does_not_raise(sdk: list[FakeMini]) -> None:
    mini = FakeMini()
    robot = SafeRobot(ReachyMiniRobot(mini))
    await robot.start()
    mini.gone = True
    await robot.close()


async def test_the_daemon_cuts_the_motors_from_outside() -> None:
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(f"{request.method} {request.url.path}")
        return httpx.Response(200, json={"status": "motors changed to disabled mode"})

    assert await stop("http://127.0.0.1:8000/", transport=httpx.MockTransport(answer))
    assert asked == ["POST /api/motors/set_mode/disabled"]
    assert not await stop("http://127.0.0.1:9")
