"""Connecting to a Reachy Mini, with the daemon and the SDK replaced."""

import asyncio
import json
import logging
import math
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pytest
from nestor_satellite import Expression, PixelFormat

from nestor_reachy import REST, Pose, ReachyMiniRobot, SafeRobot, connect
from nestor_reachy.pose import CLIP_HZ, EXPRESSIONS, SLEEP
from nestor_reachy.robot import SOFT_S, stop

from .doubles import Clock, peak_speeds, until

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
                self._answer(self.path in ("/api/motors/set_mode/disabled", "/api/media/acquire"))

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


class FakeMedia:
    """The daemon's media as the SDK serves them: the camera's latest image (BGR), and its intrinsics."""

    def __init__(self, image: Any) -> None:
        self.image = image
        self.camera = SimpleNamespace(K=[[400.0, 0.0, 320.0], [0.0, 400.0, 120.0], [0.0, 0.0, 1.0]])

    def get_frame(self) -> Any:
        return self.image


class FakeMini:
    image: Any = None  # what the head camera gives

    def __init__(self, **options: Any) -> None:
        self.options = options
        self.media = FakeMedia(self.image)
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

    def set_target(self, *, head: dict[str, Any] | None, antennas: list[float]) -> None:
        self.calls.append(("set", head, antennas))

    def goto_target(self, *, head: Any, antennas: list[float], duration: float, body_yaw: float | None = 0.0) -> None:
        self._check()
        self.calls.append(("goto", head, antennas, duration, body_yaw))

    def enable_motors(self, ids: list[str] | None = None) -> None:
        self.calls.append(("torque", True) if ids is None else ("torque", True, ids))

    def disable_motors(self, ids: list[str] | None = None) -> None:
        self._check()
        self.calls.append(("torque", False) if ids is None else ("torque", False, ids))

    def __exit__(self, *exc: object) -> None:
        self._check()
        self.exited = True


STEWART = [(-0.84, 1.40), (-1.40, 1.22), (-0.84, 1.40), (-1.40, 0.84), (-1.22, 1.40), (-1.40, 0.84)]  # the SDK's URDF


KINEMATICS: list["FakeKinematics"] = []


class FakeKinematics:
    """The SDK's analytical kinematics as far as the driver uses them: the head's six motors at the pose's z / 10 rad
    (NaN where it has no solution), after the body's yaw."""

    def __init__(self, *, automatic_body_yaw: bool) -> None:
        self.automatic_body_yaw = automatic_body_yaw
        self.body_yaws: list[float] = []
        KINEMATICS.append(self)

    def ik(self, head: dict[str, float], body_yaw: float) -> Any:
        self.body_yaws.append(body_yaw)
        joint = float("nan") if head["z"] > 30 else head["z"] / 10
        return np.array([body_yaw, *[joint] * 6])


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> list[FakeMini]:
    made: list[FakeMini] = []
    joints = "".join(f'<joint name="stewart_{i}" type="revolute"><limit lower="{low}" upper="{high}"/></joint>'
                     for i, (low, high) in enumerate(STEWART, start=1))  # fmt: skip
    (tmp_path / "robot.urdf").write_text(f'<robot name="reachy_mini">{joints}</robot>')
    monkeypatch.setitem(sys.modules, "reachy_mini.kinematics", SimpleNamespace(AnalyticalKinematics=FakeKinematics))
    monkeypatch.setitem(sys.modules, "reachy_mini.utils.constants", SimpleNamespace(URDF_ROOT_PATH=str(tmp_path)))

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
    reachy = await connect(daemon.url)
    assert reachy is not None
    robot = reachy.robot
    [mini] = sdk
    assert (mini.options["port"], mini.options["spawn_daemon"]) == (urlsplit(daemon.url).port, False)
    assert mini.options["media_backend"] == "no_media", "the robot's sound card stays free for the satellite"
    assert reachy.camera is None and reachy.eyes is None, "no camera unless asked"
    assert reachy.ears is None, "no microphone array on this machine"
    assert "POST /api/media/acquire" not in daemon.asked

    await robot.start()
    await asyncio.sleep(1 / 30)  # a frame on
    await robot.set_target(REST + Pose(roll=0.5, antennas=(0.01, -0.01)))
    await robot.close()
    (on, start, target, lie_down, off) = mini.calls
    assert on == ("torque", True) and off == ("torque", False) and mini.exited
    assert start[0] == "goto" and start[1]["pitch"] == REST.pitch and start[2] == list(REST.antennas)
    assert start[3] == SOFT_S, "from where it lies, softly"
    assert target[0] == "set" and target[1]["roll"] == pytest.approx(0.5) and target[1]["degrees"] and target[1]["mm"]
    assert lie_down == ("goto", SLEEP_HEAD, list(SLEEP.antennas), SOFT_S, None)
    assert start[4] is None, "the body is never turned"


def test_the_head_reaches_a_pose_when_the_sdks_kinematics_put_every_motor_within_its_range(
    sdk: list[FakeMini],
) -> None:
    robot = ReachyMiniRobot(FakeMini())
    assert robot.reaches(Pose(z=5)) and robot.reaches(Pose(z=-8)), "every motor within its range"
    assert not robot.reaches(Pose(z=9)), "one past its upper bound (0.84 rad)"
    assert not robot.reaches(Pose(z=-15)), "past its lower bound"
    assert not robot.reaches(Pose(z=40)), "no solution at all"
    kinematics = KINEMATICS[-1]
    assert not kinematics.automatic_body_yaw and set(kinematics.body_yaws) == {0.0}, "the body facing ahead"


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


class FaceFinder:
    """Pollen's face detector: the faces' noses at `noses`, in the image it is given; the widths it was given."""

    def __init__(self, noses: list[tuple[float, float]]) -> None:
        self.noses, self.widths = noses, []
        self.broken = False

    def detect(self, image: Any) -> list[Any]:
        if self.broken:
            raise RuntimeError("onnxruntime failed")
        self.widths.append(image.shape[1])
        return [SimpleNamespace(nose=nose) for nose in self.noses]


async def test_with_a_camera_it_films_what_the_daemon_serves_and_finds_faces_on_the_device(
    sdk: list[FakeMini], daemon: Daemon, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = np.random.default_rng(1).integers(0, 255, (240, 640, 3), dtype=np.uint8)
    monkeypatch.setattr(FakeMini, "image", image)
    finder = FaceFinder([(200.0, 60.0)])  # right of the centre, level with it, in an image half as wide
    monkeypatch.setitem(sys.modules, "reachy_mini.vision.face_detector", SimpleNamespace(FaceDetector=lambda: finder))

    reachy = await connect(daemon.url, camera=True)
    assert reachy is not None and reachy.camera is not None and reachy.eyes is not None
    [mini] = sdk
    assert mini.options["media_backend"] == "default", "the daemon keeps the camera and serves it"
    assert daemon.asked[:2] == ["GET /api/daemon/status", "POST /api/media/acquire"], "taken back if released"

    frame = await reachy.camera.read()
    assert (frame.width, frame.height, frame.format) == (640, 240, PixelFormat.BGR)
    assert frame.pixels == image.tobytes()

    [(yaw, pitch)] = await reachy.eyes.faces()
    assert finder.widths == [320], "looked for in a smaller image"
    assert yaw == pytest.approx(-math.degrees(math.atan(80 / 400))) and pitch == pytest.approx(0)
    finder.broken = True
    assert await reachy.eyes.faces() == [], "a detector that fails sees no one"
    await reachy.robot.close()


async def test_a_camera_that_gives_no_image_leaves_the_satellite_without_one(
    sdk: list[FakeMini], daemon: Daemon
) -> None:
    reachy = await connect(daemon.url, camera=True)
    assert reachy is not None and reachy.camera is None and reachy.eyes is None
    await reachy.robot.start()  # the body is still there


async def test_without_a_face_detector_the_camera_still_films(
    sdk: list[FakeMini], daemon: Daemon, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(FakeMini, "image", np.zeros((240, 640, 3), dtype=np.uint8))
    reachy = await connect(daemon.url, camera=True)
    assert reachy is not None and reachy.camera is not None and reachy.eyes is None


class FakeRespeaker:
    """The XVF3800's parameters as written, in order."""

    def __init__(self) -> None:
        self.written: list[tuple[str, list[float]]] = []
        self.broken = False

    def write(self, name: str, values: list[float]) -> None:
        if self.broken:
            raise OSError("usb")
        self.written.append((name, values))


class FakeArray:
    """The ReSpeaker's direction of arrival: `readings` in turn (an exception is raised); its parameters."""

    def __init__(self, available: bool, readings: list[Any]) -> None:
        self.available, self.readings, self.closed = available, readings, False
        self.respeaker = FakeRespeaker()

    def get_DoA(self) -> Any:
        reading = self.readings.pop(0)
        if isinstance(reading, Exception):
            raise reading
        return reading

    def close(self) -> None:
        self.closed = True


async def test_the_microphone_arrays_direction_says_where_a_voice_is_from_the_head(
    sdk: list[FakeMini], daemon: Daemon, monkeypatch: pytest.MonkeyPatch
) -> None:
    array = FakeArray(True, [(0.0, True), (math.pi, True), (math.pi / 2, True), (math.pi / 2, False), None,
                             OSError("usb"), (0.0, True)])  # fmt: skip
    monkeypatch.setitem(sys.modules, "reachy_mini.media.audio_doa", SimpleNamespace(AudioDoA=lambda: array))
    reachy = await connect(daemon.url)
    assert reachy is not None and reachy.ears is not None
    ears = reachy.ears
    heard = [await ears.voice() for _ in range(7)]
    assert heard == [90, -90, 0, None, None, None, 90], "left, right, ahead; no speech, no reading, a failed read"
    await ears.close()
    assert array.closed


async def test_an_array_that_does_not_answer_gives_no_direction(
    sdk: list[FakeMini], daemon: Daemon, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        sys.modules, "reachy_mini.media.audio_doa", SimpleNamespace(AudioDoA=lambda: FakeArray(False, []))
    )
    reachy = await connect(daemon.url)
    assert reachy is not None and reachy.ears is None


async def test_with_its_head_lying_the_antennas_alone_are_powered_and_moved(sdk: list[FakeMini]) -> None:
    mini, clock = FakeMini(), Clock()
    robot = SafeRobot(ReachyMiniRobot(mini), clock=clock)
    await robot.rest()
    mini.calls.clear()
    await robot.perk()
    for _ in range(20):
        clock.now += 1 / 30
        await robot.set_target(Pose(pitch=-10, antennas=(-0.5, 0.5)))
    await robot.rest()
    on, moved, *_, lie_down, off = mini.calls
    assert on == ("torque", True, ["right_antenna", "left_antenna"]), "the head's motors stay off"
    assert moved[0] == "set" and moved[1] is None, "no head target"
    assert lie_down == ("goto", None, list(SLEEP.antennas), SOFT_S, None), "the antennas fold, the head left as it lies"
    assert off == ("torque", False)


async def test_the_array_listens_toward_a_direction_then_all_around_again(
    sdk: list[FakeMini], daemon: Daemon, monkeypatch: pytest.MonkeyPatch
) -> None:
    array = FakeArray(True, [])
    monkeypatch.setitem(sys.modules, "reachy_mini.media.audio_doa", SimpleNamespace(AudioDoA=lambda: array))
    reachy = await connect(daemon.url)
    assert reachy is not None and reachy.ears is not None
    await reachy.ears.focus(30.0)  # to its left, as the direction of arrival says it
    written = dict(array.respeaker.written)
    azimuths = written["AEC_FIXEDBEAMSAZIMUTH_VALUES"]
    assert sum(azimuths) / 2 == pytest.approx(math.radians(60)), "the direction of arrival's own angle"
    assert azimuths[1] - azimuths[0] > 0, "two beams, either side"
    assert written["AEC_FIXEDBEAMSGATING"] == [1] and array.respeaker.written[-1] == ("AEC_FIXEDBEAMSONOFF", [1])
    array.respeaker.written.clear()
    await reachy.ears.focus(40.0)  # the person moved
    assert [name for name, _ in array.respeaker.written] == ["AEC_FIXEDBEAMSAZIMUTH_VALUES"], "only what changed"
    await reachy.ears.unfocus()
    assert array.respeaker.written[-1] == ("AEC_FIXEDBEAMSONOFF", [0])
    await reachy.ears.focus(30.0)
    assert array.respeaker.written[-1] == ("AEC_FIXEDBEAMSONOFF", [1]), "on again"
    array.respeaker.broken = True
    await reachy.ears.focus(0.0)  # a failed write is logged, not raised


class FakeMove:
    """A recorded move as the SDK reads it from its file: the head rolling at `hz` for 2 s."""

    def __init__(self, move: dict[str, float]) -> None:
        self.amplitude, self.hz = move["amplitude"], move["hz"]
        self.timestamps = [k / 100 for k in range(200)]

    def evaluate(self, t: float) -> tuple[Any, Any, float]:
        roll = math.radians(self.amplitude * math.sin(2 * math.pi * self.hz * t))
        c, s = math.cos(roll), math.sin(roll)
        head = np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0.01], [0, 0, 0, 1]])
        return head, np.array([-0.2, 0.2]), 0.0


def library(monkeypatch: pytest.MonkeyPatch, download: Any) -> None:
    """Pollen's emotions library, fetched by `download` (as `huggingface_hub.snapshot_download`)."""
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    monkeypatch.setitem(sys.modules, "reachy_mini.motion.recorded_move",
                        SimpleNamespace(DEFAULT_EMOTIONS_DATASET="pollen-robotics/reachy-mini-emotions-library",
                                        SOUND_EXTENSIONS=(".wav", ".ogg"), RecordedMove=FakeMove))  # fmt: skip


async def test_pollens_recorded_emotions_within_reach_replace_the_drawn_ones_once_fetched_alone(
    sdk: list[FakeMini], daemon: Daemon, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    import soundfile

    (tmp_path / "laughing2.json").write_text(json.dumps({"amplitude": 12, "hz": 2.0}))
    soundfile.write(tmp_path / "laughing2.ogg", np.full((800, 2), 0.25), 8000)
    (tmp_path / "enthusiastic2.json").write_text(json.dumps({"amplitude": 45, "hz": 0.5}))  # beyond the limits
    fetched, fetching = [], threading.Event()

    def download(name: str, **options: Any) -> str:
        assert name == "pollen-robotics/reachy-mini-emotions-library"
        fetched.append(options)
        fetching.wait(5)
        return str(tmp_path)

    library(monkeypatch, download)
    reachy = await connect(daemon.url)
    assert reachy is not None and dict(reachy.expressions) == EXPRESSIONS, "the voice does not wait for them"
    fetching.set()
    expressions = reachy.expressions
    await until(lambda: expressions[Expression.JOY] != EXPRESSIONS[Expression.JOY])
    assert all(sorted(o["allow_patterns"]) == ["enthusiastic2.*", "laughing2.*", "resigned1.*", "thoughtful2.*"]
               for o in fetched), "only their files"  # fmt: skip
    joy = expressions[Expression.JOY]
    assert 11.5 < max(p.roll for p in joy.samples) < 12.5, "the recording, as large as it was"
    assert peak_speeds(joy.samples, 1 / CLIP_HZ).angle_deg_s > 140, "and as quick"
    assert joy.sound is not None and joy.sound.rate == 8000 and len(joy.sound.pcm) == 1600, "its sound, mono"
    assert expressions[Expression.EXCITED] == EXPRESSIONS[Expression.EXCITED], "beyond the limits: the drawn one"
    assert expressions[Expression.SIGH] == EXPRESSIONS[Expression.SIGH], "missing: the drawn one"


async def test_without_the_emotions_library_the_drawn_expressions_stay(
    sdk: list[FakeMini], daemon: Daemon, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def offline(name: str, **options: Any) -> str:
        raise OSError("no network")

    library(monkeypatch, offline)
    with caplog.at_level(logging.INFO):
        reachy = await connect(daemon.url)
        await until(lambda: "no recorded emotions" in caplog.text)
    assert reachy is not None and dict(reachy.expressions) == EXPRESSIONS
