"""Connecting to a Reachy Mini, with the daemon and the SDK replaced."""

import math
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import pytest

from nestor_reachy import REST, Pose, ReachyMiniRobot, SafeRobot, connect
from nestor_reachy.pose import SLEEP, travel_s
from nestor_reachy.robot import MIN_JERK_PEAK, SOFT_S, stop

SLEEP_HEAD = "the SDK's sleep pose"


class Daemon:
    """A Reachy Mini daemon's status and motors routes on a local port; the requests it was sent, in order."""

    def __init__(self) -> None:
        self.asked: list[str] = []
        asked = self.asked

        class Routes(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self._answer(self.path == "/api/daemon/status")

            def do_POST(self) -> None:
                self._answer(self.path == "/api/motors/set_mode/disabled")

            def _answer(self, known: bool) -> None:
                asked.append(f"{self.command} {self.path}")
                self.send_response(200 if known else 404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:  # no request log in the test output
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Routes)
        self.url = f"http://127.0.0.1:{self._server.server_port}/"
        threading.Thread(target=self._server.serve_forever, args=(0.01,), daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def daemon() -> Iterator[Daemon]:
    running = Daemon()
    yield running
    running.close()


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


async def test_the_robot_is_driven_through_the_safety_policy(sdk: list[FakeMini], daemon: Daemon) -> None:
    robot = await connect(daemon.url)
    assert isinstance(robot, SafeRobot)
    [mini] = sdk
    assert (mini.options["port"], mini.options["spawn_daemon"]) == (urlsplit(daemon.url).port, False)
    assert mini.options["media_backend"] == "no_media", "the robot's sound card stays free for the satellite"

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


async def test_without_a_daemon_there_is_no_body(daemon: Daemon) -> None:
    assert await connect("http://127.0.0.1:9") is None
    assert await connect(f"{daemon.url}elsewhere") is None, "something else answers on that port"


async def test_without_the_sdk_there_is_no_body(monkeypatch: pytest.MonkeyPatch, daemon: Daemon) -> None:
    monkeypatch.setitem(sys.modules, "reachy_mini", None)
    assert await connect(daemon.url) is None


async def test_a_robot_that_refuses_the_connection_gives_no_body(
    monkeypatch: pytest.MonkeyPatch, daemon: Daemon
) -> None:
    def refused(**options: Any) -> FakeMini:
        raise ConnectionError("refused")

    monkeypatch.setitem(sys.modules, "reachy_mini", SimpleNamespace(ReachyMini=refused))
    assert await connect(daemon.url) is None


async def test_closing_a_lost_robot_does_not_raise(sdk: list[FakeMini]) -> None:
    mini = FakeMini()
    robot = SafeRobot(ReachyMiniRobot(mini))
    await robot.start()
    mini.gone = True
    await robot.close()


async def test_the_daemon_cuts_the_motors_from_outside(daemon: Daemon) -> None:
    assert await stop(daemon.url)
    assert daemon.asked == ["POST /api/motors/set_mode/disabled"]
    assert not await stop(f"{daemon.url}elsewhere"), "something else answers on that port"
    assert not await stop("http://127.0.0.1:9")
