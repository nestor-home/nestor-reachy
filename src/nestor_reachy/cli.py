"""`nestor-reachy`: Reachy Mini as a satellite of a Nestor core.

    nestor-reachy twin --headless            # the simulated robot (MuJoCo), needs the `reachy` extra
    nestor-reachy run --room salon --pairing-uri "nestor+http://nestor.local:8471/?code=K7QF2M9X"
    nestor-reachy run --core http://nestor.local:8471 --room salon   # once paired, or to pair by its device code
    nestor-reachy run --room salon --motors --input-device "Reachy Mini Audio" --output-device "Reachy Mini Audio"
    nestor-reachy stop                       # emergency stop: the motors off at once

Reachy has no screen: give it the pairing URI of an enrollment code made in Nestor (flag, or `NESTOR_PAIRING_URI`), or
type in Nestor the code it says on its speaker (and logs). Its microphone goes to Nestor only once woken: by its word
("hey jarvis" unless `--wake-word` says otherwise), heard on the device, or by Enter with `--enter-to-talk` (an empty
line wakes it, another cuts it off). The voice goes through the machine's default microphone and speaker (`audio`
extra), or the PortAudio devices named by `--input-device` and `--output-device` (the robot's own: "Reachy Mini Audio").

The twin always moves; a physical robot's motors move only with `--motors`, under the safety policy of
`nestor_reachy.robot` (bounded speed, soft start and stop, motors off after `--sleep-after` minutes asleep).
`nestor-reachy stop`, or SIGQUIT to the running driver, turns the motors off at once, until it starts again. With
`--managed`, a person can update it from Nestor: it installs the newer version from
PyPI into the environment it runs from, then starts again with the same command (run it under a service manager all
the same).
"""

import argparse
import asyncio
import contextlib
import fcntl
import logging
import os
import shutil
import signal
import sys
import tempfile
from collections.abc import Generator, Sequence
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

from nestor_satellite import InvalidEnrollment, PairingFailed
from nestor_satellite.cli import follow_stdin

from nestor_reachy.driver import DISTRIBUTION, ReachySatellite
from nestor_reachy.robot import DAEMON, connect, stop


def parse(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="nestor-reachy", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="connect the robot to a Nestor core")
    run.add_argument(
        "--core", help="the core's voice server, e.g. http://nestor.local:8471 (default: the pairing URI's)"
    )
    enrollment = run.add_mutually_exclusive_group()
    enrollment.add_argument("--pairing-uri", help="pair with this enrollment code's URI (default: $NESTOR_PAIRING_URI)")
    enrollment.add_argument("--pairing-code", help="pair with this enrollment code (default: $NESTOR_PAIRING_CODE)")
    run.add_argument("--lang", help="the language of what it says, en or fr (default: the environment's)")
    run.add_argument("--room", required=True, help="the room the robot is in (a slug: salon, cuisine…)")
    run.add_argument("--id", help="this robot's id (default: reachy-<room>)")
    run.add_argument("--daemon", default=DAEMON, help=f"the Reachy Mini daemon (default: {DAEMON})")
    run.add_argument(
        "--motors", action="store_true", help="move a physical robot's motors (the simulated twin always moves)"
    )
    run.add_argument(
        "--sleep-after", type=float, default=5.0, help="minutes asleep before the motors go off (default: 5)"
    )
    run.add_argument("--token-file", help="where the token is kept (default: ~/.config/nestor-reachy/<id>.json)")
    run.add_argument(
        "--wake-word",
        default="hey_jarvis",
        help="wake on this word, heard on the device: hey_jarvis (default), okay_nabu, hey_mycroft, alexa, or a "
        "microWakeWord JSON file",
    )
    run.add_argument("--wake-threshold", type=float, help="how sure of the word, from 0 to 1 (default: the model's)")
    run.add_argument(
        "--enter-to-talk", action="store_true", help="an empty line on stdin wakes it, another cuts it off"
    )
    run.add_argument("--input-device", help="PortAudio input device, name or index (default: the system's)")
    run.add_argument("--output-device", help="PortAudio output device, name or index (default: the system's)")
    run.add_argument(
        "--managed", action="store_true", help="a person can update it from Nestor (from PyPI, into this environment)"
    )
    run.add_argument("-v", "--verbose", action="store_true")
    emergency = commands.add_parser("stop", help="emergency stop: the robot's motors off at once, no motion")
    emergency.add_argument("--daemon", default=DAEMON, help=f"the Reachy Mini daemon (default: {DAEMON})")
    twin = commands.add_parser("twin", help="start the simulated Reachy Mini (MuJoCo daemon)")
    twin.add_argument("--headless", action="store_true", help="no window")
    return parser.parse_args(argv)


async def serve(args: argparse.Namespace) -> None:
    from nestor_satellite.detectors import MicroWakeWord, SileroVad
    from nestor_satellite.devices import Microphone, Speaker
    from nestor_satellite.pypi import PypiUpdater

    # What can fail without the robot fails before connecting to it.
    wake_word = MicroWakeWord(args.wake_word, threshold=args.wake_threshold)
    listing = _drivers()
    device_id = args.id or f"reachy-{args.room}"

    robot = await connect(args.daemon, motors=args.motors)
    try:
        satellite = ReachySatellite(
            args.core,
            args.room,
            robot=robot,
            tokens=args.token_file or f"~/.config/nestor-reachy/{device_id}.json",
            source=Microphone(device=_device(args.input_device)),
            sink=Speaker(device=_device(args.output_device)),
            wake_word=wake_word,
            vad=SileroVad(),
            device_id=device_id,
            enrollment=args.pairing_uri or args.pairing_code,
            locale=args.lang,
            updater=PypiUpdater(f"{DISTRIBUTION}[audio]", module="nestor_reachy") if args.managed else None,
            sleep_after_s=args.sleep_after * 60,
        )
    except BaseException:  # a bad enrollment: the robot is let go (P3) before the program ends
        if robot is not None:
            await robot.close()
        raise
    loop = asyncio.get_running_loop()
    running = cast(asyncio.Task[None], asyncio.current_task())

    def leave() -> None:
        """P3: a soft stop on the way out; asked again while it lies down, the motors off at once (P4)."""
        if running.cancelling():
            satellite.halt()
        else:
            running.cancel()

    handlers = {signal.SIGQUIT: satellite.halt, signal.SIGTERM: leave, signal.SIGINT: leave}
    for number, handler in handlers.items():
        loop.add_signal_handler(number, handler)
    talking = asyncio.create_task(follow_stdin(satellite.satellite, talking=True)) if args.enter_to_talk else None
    try:
        with _driving(listing, args.daemon):  # from now on, `nestor-reachy stop` reaches it
            await satellite.run()
    finally:
        if talking is not None:
            talking.cancel()
        for number in handlers:
            loop.remove_signal_handler(number)


async def emergency_stop(daemon: str) -> tuple[int, bool]:
    """P4 from another terminal: the drivers of this daemon run by this user are told (SIGQUIT), so that none turns
    the motors on again, then the daemon turns them off, even under a driver that hangs. How many drivers were told,
    and whether the daemon cut the motors."""
    key, told = _daemon_key(daemon), 0
    with contextlib.suppress(OSError):  # whatever happens here, the daemon turns the motors off below
        for entry in _drivers().glob("*.pid"):
            with contextlib.suppress(OSError, ValueError):
                if _drives(entry, key):
                    os.kill(int(entry.stem), signal.SIGQUIT)
                    told += 1
    return told, await stop(daemon)


def _drives(entry: Path, key: str) -> bool:
    """Whether the driver listed in `entry` runs and drives the daemon of `key`. A running driver holds its file
    locked: a free lock is a driver gone without cleaning up, whose listing is cleared."""
    with entry.open() as file:
        try:
            fcntl.flock(file, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return file.read() == key
        entry.unlink()
        return False


@contextlib.contextmanager
def _driving(listing: Path, daemon: str) -> Generator[None]:
    """This process drives `daemon` for as long as it runs: its pid file in `listing`, locked while it lives."""
    entry, draft = listing / f"{os.getpid()}.pid", listing / f"{os.getpid()}.draft"
    with draft.open("w") as file:
        fcntl.flock(file, fcntl.LOCK_EX)  # locked before it is listed: never taken for a leftover
        file.write(_daemon_key(daemon))
        file.flush()
        draft.replace(entry)
        try:
            yield
        finally:
            entry.unlink(missing_ok=True)


def _drivers() -> Path:
    """Where this user's running drivers are listed, private to them: the temporary directory, which a service and a
    login shell share (a service may have no `XDG_RUNTIME_DIR`)."""
    root = Path(tempfile.gettempdir()) / f"nestor-reachy-{os.getuid()}"
    root.mkdir(mode=0o700, exist_ok=True)
    if root.stat().st_uid != os.getuid():  # in a shared /tmp, another user could list any of ours to be signalled
        raise PermissionError(f"{root} belongs to another user")
    return root


def _daemon_key(daemon: str) -> str:
    """One spelling per daemon: `http://localhost:8000/` and `http://127.0.0.1:8000` are the same."""
    url = urlsplit(daemon)
    host = "127.0.0.1" if url.hostname in ("localhost", "::1") else url.hostname
    return f"{url.scheme}://{host}:{url.port or 80}"


def _device(value: str | None) -> int | str | None:
    return int(value) if value is not None and value.isdigit() else value


def twin(headless: bool) -> None:
    """Replace this process with the Reachy Mini daemon in simulation, on the default port. Its window
    needs MuJoCo's `mjpython` on macOS; headless, the plain interpreter is enough."""
    python = (
        sys.executable
        if headless
        else shutil.which("mjpython") or os.path.join(os.path.dirname(sys.executable), "mjpython")
    )
    args = [python, "-m", "reachy_mini.daemon.app.main", "--sim", "--no-media", "--scene", "minimal",
            "--fastapi-host", "127.0.0.1", "--fastapi-port", "8000", "--no-preload-datasets",
            "--dataset-update-interval", "0", *(["--headless"] if headless else [])]  # fmt: skip
    os.execve(python, args, {**os.environ, "REACHY_MINI_TELEMETRY": "0"})


def main(argv: Sequence[str] | None = None) -> None:
    args = parse(argv)
    if args.command == "twin":
        twin(args.headless)
        return
    if args.command == "stop":
        told, cut = asyncio.run(emergency_stop(args.daemon))
        if not told:
            print(f"nestor-reachy: no driver of {args.daemon} running as this user was told", file=sys.stderr)
        if not cut:
            sys.exit(f"nestor-reachy: no Reachy Mini daemon at {args.daemon} turned the motors off")
        return
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    with contextlib.suppress(KeyboardInterrupt, asyncio.CancelledError):
        try:
            asyncio.run(serve(args))
        except (InvalidEnrollment, ValueError) as error:  # ValueError: also an unknown wake word
            sys.exit(f"nestor-reachy: {error}")
        except PairingFailed:
            sys.exit(1)  # already said why, in the log
