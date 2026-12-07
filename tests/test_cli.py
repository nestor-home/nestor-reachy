import asyncio
import io
import os
import signal
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest
from nestor_satellite import (
    AUDIO_CAPTURE,
    PAIRING_CODE,
    PAIRING_URI,
    SPEECH_ACTIVITY,
    UPDATE,
    PairingFailed,
    Satellite,
    Waking,
    detectors,
)
from nestor_satellite.detectors import MicroWakeWord

from nestor_reachy import ReachySatellite, SafeRobot, cli

from .doubles import RecordingRobot


@pytest.fixture(autouse=True)
def no_pairing_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PAIRING_URI, raising=False)
    monkeypatch.delenv(PAIRING_CODE, raising=False)


async def test_run_connects_the_twin_and_runs_the_satellite_in_its_room(monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[ReachySatellite] = []

    async def twin(url: str, *, motors: bool) -> SafeRobot:
        assert (url, motors) == ("http://127.0.0.1:8000", False)
        return SafeRobot(RecordingRobot())

    async def run(self: ReachySatellite) -> None:
        ran.append(self)

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace())
    monkeypatch.setattr(cli, "connect", twin)
    monkeypatch.setattr(ReachySatellite, "run", run)
    await cli.serve(cli.parse(["run", "--core", "http://nestor.local:8471", "--room", "bureau"]))

    [satellite] = ran
    device = satellite.satellite.manifest.device
    assert (device.id, device.room, device.model) == ("reachy-bureau", "bureau", "reachy-mini")
    assert satellite.satellite.tokens.path.name == "reachy-bureau.json"
    assert satellite.satellite.manifest.software.name == "nestor-reachy", "it names its own package"
    assert UPDATE not in satellite.satellite.manifest.names, "updated from Nestor only when managed"


@pytest.mark.parametrize("managed", [False, True])
async def test_a_managed_robot_can_be_updated_from_nestor(monkeypatch: pytest.MonkeyPatch, managed: bool) -> None:
    ran: list[ReachySatellite] = []

    async def twin(url: str, *, motors: bool) -> SafeRobot:
        return SafeRobot(RecordingRobot())

    async def run(self: ReachySatellite) -> None:
        ran.append(self)

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace())
    monkeypatch.setattr(cli, "connect", twin)
    monkeypatch.setattr(ReachySatellite, "run", run)
    flags = ["--managed"] if managed else []
    await cli.serve(cli.parse(["run", "--core", "http://nestor.local:8471", "--room", "bureau", *flags]))

    [satellite] = ran
    assert (UPDATE in satellite.satellite.manifest.names) is managed


async def test_a_pairing_uri_is_all_a_headless_robot_needs(monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[ReachySatellite] = []

    async def no_twin(url: str, *, motors: bool) -> None:
        return None

    async def run(self: ReachySatellite) -> None:
        ran.append(self)

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace())
    monkeypatch.setattr(cli, "connect", no_twin)
    monkeypatch.setattr(ReachySatellite, "run", run)
    uri = "nestor+https://nestor.example.org/?code=K7QF2M9X"
    await cli.serve(cli.parse(["run", "--room", "salon", "--pairing-uri", uri, "--lang", "fr"]))
    monkeypatch.setenv(PAIRING_URI, uri)
    await cli.serve(cli.parse(["run", "--room", "salon"]))

    assert [r.satellite.core for r in ran] == ["https://nestor.example.org"] * 2
    assert ran[0].satellite.messages.language == "fr"


def test_a_robot_that_cannot_be_configured_or_paired_exits_with_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace())

    async def no_twin(url: str, *, motors: bool) -> None:
        return None

    monkeypatch.setattr(cli, "connect", no_twin)
    with pytest.raises(SystemExit, match="NESTOR_PAIRING_URI"):
        cli.main(["run", "--room", "salon", "--pairing-code", "K7QF2M9X", "--lang", "en"])

    async def refused(self: ReachySatellite) -> None:
        raise PairingFailed("update the device")

    monkeypatch.setattr(ReachySatellite, "run", refused)
    with pytest.raises(SystemExit) as exited:
        cli.main(["run", "--core", "http://h:8471", "--room", "salon"])
    assert exited.value.code == 1


def test_main_runs_until_interrupted(monkeypatch: pytest.MonkeyPatch) -> None:
    async def serve(args: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "serve", serve)
    cli.main(["run", "--core", "http://h:8471", "--room", "salon", "-v"])


def test_twin_starts_the_simulated_daemon(monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[list[str]] = []
    monkeypatch.setattr(
        os, "execve", lambda python, args, env: started.append([python, *args, env["REACHY_MINI_TELEMETRY"]])
    )
    cli.main(["twin", "--headless"])
    cli.main(["twin"])
    headless, windowed = started
    assert headless[0] == sys.executable, "no viewer: no need for mjpython"
    assert "--sim" in headless and "--headless" in headless and headless[-1] == "0"
    assert windowed[0].endswith("mjpython") and "--headless" not in windowed


async def serve_until(monkeypatch: pytest.MonkeyPatch, argv: list[str], during: Any) -> ReachySatellite:
    """Run `serve` with `argv`, the satellite's own run replaced by `during(reachy)`."""
    ran: list[ReachySatellite] = []

    async def no_twin(url: str, *, motors: bool) -> None:
        return None

    async def run(self: ReachySatellite) -> None:
        ran.append(self)
        await during(self)

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace())
    monkeypatch.setattr(cli, "connect", no_twin)
    monkeypatch.setattr(ReachySatellite, "run", run)
    await cli.serve(cli.parse(["run", "--core", "http://h:8471", "--room", "salon", *argv]))
    return ran[0]


async def nothing(reachy: ReachySatellite) -> None:
    return None


async def test_it_wakes_on_hey_jarvis_and_reports_speech_in_the_room_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reachy = await serve_until(monkeypatch, [], nothing)
    assert {AUDIO_CAPTURE, SPEECH_ACTIVITY} <= reachy.satellite.manifest.names, "it hears the room while asleep (W7)"
    assert reachy.satellite.waking is Waking.ASLEEP


def test_its_word_and_threshold_are_set_on_its_command(monkeypatch: pytest.MonkeyPatch) -> None:
    made: list[tuple[str, float | None]] = []

    class Word(MicroWakeWord):
        def __init__(self, model: str, *, threshold: float | None = None) -> None:
            made.append((model, threshold))
            super().__init__(model, threshold=threshold)

    monkeypatch.setattr(detectors, "MicroWakeWord", Word)
    asyncio.run(serve_until(monkeypatch, ["--wake-word", "okay_nabu", "--wake-threshold", "0.8"], nothing))
    assert made == [("okay_nabu", 0.8)]
    with pytest.raises(SystemExit, match="no wake word model"):
        cli.main(["run", "--core", "http://h:8471", "--room", "salon", "--wake-word", "hey_nestor"])


async def test_signals_mute_and_unmute_it_and_it_can_start_muted(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Waking] = []

    async def signalled(reachy: ReachySatellite) -> None:
        seen.append(reachy.satellite.waking)
        os.kill(os.getpid(), signal.SIGUSR2)
        await asyncio.sleep(0.05)
        seen.append(reachy.satellite.waking)
        os.kill(os.getpid(), signal.SIGUSR1)
        await asyncio.sleep(0.05)
        seen.append(reachy.satellite.waking)

    await serve_until(monkeypatch, ["--muted"], signalled)
    assert seen == [Waking.MUTED, Waking.ASLEEP, Waking.MUTED]


async def test_with_enter_to_talk_each_line_wakes_it_or_cuts_it_off(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    pressed: list[str] = []
    awake = iter([False, True])  # the first line finds no audio link yet, the second wakes it
    monkeypatch.setattr(Satellite, "cancel", lambda self: pressed.append("cancel") or len(pressed) > 3)
    monkeypatch.setattr(Satellite, "wake", lambda self: pressed.append("wake") or next(awake))
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n\n\n"))

    async def pressing(reachy: ReachySatellite) -> None:
        await asyncio.sleep(0.1)

    await serve_until(monkeypatch, ["--enter-to-talk", "--lang", "en"], pressing)
    assert pressed == ["cancel", "wake", "cancel", "wake", "cancel"], "asleep a line wakes it, awake it cuts it off"
    assert "Not awake" in caplog.text, "a line that could not wake it says why"


def body(monkeypatch: pytest.MonkeyPatch, robot: RecordingRobot) -> list[bool]:
    """`connect` gives a body made of `robot`; the consents it was given, in order."""
    consents: list[bool] = []

    async def connect(url: str, *, motors: bool) -> SafeRobot:
        consents.append(motors)
        return SafeRobot(robot)

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace())
    monkeypatch.setattr(cli, "connect", connect)
    return consents


async def test_the_motors_of_a_physical_robot_move_only_with_the_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    consents = body(monkeypatch, RecordingRobot())
    monkeypatch.setattr(ReachySatellite, "run", nothing)
    await cli.serve(cli.parse(["run", "--core", "http://h:8471", "--room", "salon"]))
    await cli.serve(cli.parse(["run", "--core", "http://h:8471", "--room", "salon", "--motors"]))
    assert consents == [False, True]


async def test_sigquit_cuts_the_motors_at_once_and_sigterm_stops_softly(monkeypatch: pytest.MonkeyPatch) -> None:
    motors = RecordingRobot()
    body(monkeypatch, motors)
    monkeypatch.setattr(Satellite, "run", lambda self: asyncio.Event().wait())
    serving = asyncio.create_task(cli.serve(cli.parse(["run", "--core", "http://h:8471", "--room", "salon"])))
    await asyncio.sleep(0.2)
    os.kill(os.getpid(), signal.SIGTERM)
    with pytest.raises(asyncio.CancelledError):
        await serving
    assert motors.events[-2:] == [("lie down", 2.0), ("torque", False)] and motors.closed, "a soft stop"

    motors = RecordingRobot()
    body(monkeypatch, motors)
    serving = asyncio.create_task(cli.serve(cli.parse(["run", "--core", "http://h:8471", "--room", "salon"])))
    await asyncio.sleep(0.2)
    os.kill(os.getpid(), signal.SIGQUIT)
    await asyncio.sleep(0.1)
    sent = len(motors.targets)
    assert motors.events[-1] == ("torque", False)
    await asyncio.sleep(0.1)
    assert len(motors.targets) == sent, "no motion after the emergency stop"
    serving.cancel()
    with pytest.raises(asyncio.CancelledError):
        await serving
    assert motors.events[-1] == ("torque", False) and ("lie down", 2.0) not in motors.events, "never moved again"


def test_stop_cuts_the_motors_through_the_daemon_and_tells_every_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    told: list[list[str]] = []
    answers = iter([True, False])

    async def stop(url: str) -> bool:
        assert url == "http://127.0.0.1:8000"
        return next(answers)

    monkeypatch.setattr(cli, "stop", stop)
    monkeypatch.setattr(subprocess, "run", lambda command, check: told.append(command))
    cli.main(["stop"])
    with pytest.raises(SystemExit, match="no Reachy Mini daemon"):
        cli.main(["stop"])
    assert told == [["pkill", "-QUIT", "-f", "nestor-reachy run"]] * 2, "drivers are told even when the daemon is not"
