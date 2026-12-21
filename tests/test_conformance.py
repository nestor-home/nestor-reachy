"""The Reachy driver against the Nestor server's black-box conformance suite, robot mocked."""

import numpy as np
import pytest
from nestor.adapters.channels.satellites.conformance import Launch, check_satellite
from nestor.adapters.i18n import FluentLocalizer, catalogue_dirs
from nestor_satellite import (
    AUDIO_CAPTURE,
    AUDIO_PLAYBACK,
    EXPRESSION,
    HEAD_MOTION,
    IDENTIFY,
    TEXT_DISPLAY,
    TEXT_INPUT,
    VIDEO_CAPTURE,
    Camera,
    PairingMethod,
    RecordingSink,
)

from nestor_reachy import REST, Animator, ReachySatellite, SafeRobot
from nestor_reachy.robot import SOFT_S, HeadCamera

from .doubles import RecordingRobot, ToneSource, laid_down, spread

ENGLISH = FluentLocalizer(catalogue_dirs(["nestor"]))  # the suite's checks, as its report names them


class Driver:
    """As the suite launches it: a fresh robot satellite per scenario, its token in the given folder."""

    def __init__(self, robot: RecordingRobot | None, camera: Camera | None = None) -> None:
        self.robot, self.camera = robot, camera
        self.sink = RecordingSink()
        self.reachy: ReachySatellite | None = None

    async def __call__(self, launch: Launch) -> None:
        robot = SafeRobot(self.robot) if self.robot is not None else None
        self.reachy = ReachySatellite(launch.url, "salon", robot=robot, camera=self.camera,
                                      tokens=launch.state / "token.json",
                                      source=ToneSource(), sink=self.sink, enrollment=launch.pairing_uri,
                                      environ={}, poll_s=0.1)  # fmt: skip
        await self.reachy.run()


async def test_the_reachy_driver_conforms_and_its_head_follows_the_intents(monkeypatch: pytest.MonkeyPatch) -> None:
    told = bytearray()  # what the body was told its speaker plays
    monkeypatch.setattr(Animator, "played", lambda self, pcm, rate: told.extend(pcm))
    robot = RecordingRobot()
    driver = Driver(robot)
    findings = await check_satellite(driver, deadline_s=10)

    assert findings.passed, findings.failures()
    checks = {ENGLISH.format(f.check, "en") for f in findings.items}
    assert {
        "acknowledges intent.expression within 1 s",
        "acknowledges intent.beat within 1 s",
        "keeps polling after a pending identify (I1)",
        "acknowledges intent.identify within 1 s",
        "pairs with the enrollment code of NESTOR_PAIRING_URI, no code typed (P3, P4)",
        "gathers its WebRTC candidates with the servers the core gave it last, with its own credentials (R1)",
        "makes its voice again with the servers of intent.ice while it rests (R1)",
    } <= checks
    assert driver.sink.played, "the core's voice reached the speaker"
    assert told == driver.sink.played, "and the body heard all of it, to sway with it"
    assert max(map(spread, robot.targets)) - spread(REST) > 0.8, "the expression moved the antennas"
    at_rest = [p for p in robot.targets if (p.roll, p.pitch, p.yaw, p.z) == (REST.roll, REST.pitch, REST.yaw, REST.z)]
    assert any(abs(p.antennas[1] - REST.antennas[1]) > 0.2 for p in at_rest), "it wiggled while waiting to pair"
    assert robot.events[:2] == [("torque", True), ("goto", REST, SOFT_S)], "a soft start"
    assert laid_down(robot.events) and robot.closed, "a soft stop"


async def test_without_a_robot_it_is_still_a_conforming_voice_satellite() -> None:
    driver = Driver(None)
    findings = await check_satellite(driver, deadline_s=10)
    assert findings.passed, findings.failures()
    assert driver.reachy is not None
    manifest = driver.reachy.satellite.manifest
    assert {AUDIO_CAPTURE, AUDIO_PLAYBACK} <= manifest.names, "its microphone and speaker declare the audio"
    body_or_screen = {EXPRESSION, HEAD_MOTION, IDENTIFY, TEXT_DISPLAY, TEXT_INPUT}
    assert not body_or_screen & manifest.names, "no body, no screen"
    assert [t.name for t in manifest.tools] == ["volume"], "no gestures, only the speaker's volume"
    assert manifest.pairing_methods == (PairingMethod.SPEECH, PairingMethod.PROVISIONING), "it says its code"
    driver.reachy.halt()  # an emergency stop has no motors to cut: the voice satellite goes on


class DaemonMedia:
    """The daemon's media as the Reachy SDK serves them: the head camera's latest image, BGR."""

    def __init__(self) -> None:
        self.image = np.full((240, 320, 3), (16, 128, 235), dtype=np.uint8)

    def get_frame(self) -> np.ndarray:
        return self.image


async def test_with_its_head_camera_it_films_in_the_sessions_nestor_opens() -> None:
    driver = Driver(RecordingRobot(), HeadCamera(DaemonMedia()))
    findings = await check_satellite(driver, deadline_s=10)
    assert findings.passed, findings.failures()
    assert driver.reachy is not None and VIDEO_CAPTURE in driver.reachy.satellite.manifest.names
    checks = {ENGLISH.format(f.check, "en") for f in findings.items}
    assert {"sends its camera's video in the session (M1)", "sends a still picture when asked"} <= checks
