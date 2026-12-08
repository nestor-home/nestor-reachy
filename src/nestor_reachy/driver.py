"""Reachy Mini as a satellite: the SDK's connection, with the animator as its body.

Without a robot (no daemon reachable), it is still a voice satellite: it then declares no motion. Its audio
capabilities follow from the microphone and the speaker it is given; it has no screen, so no text. Its microphone
goes to the core only once woken, by its `wake_word` heard on the device or by `satellite.wake()`; its `vad` tells
the core when people speak in the room while it sleeps, without sending a sound. The body shows it: head lowered
asleep, raised with antennas perked the moment it wakes.

Reachy has a speaker and no screen: it is paired with an enrollment code (a pairing URI given in its
configuration, `NESTOR_PAIRING_URI` by default), or by typing in Nestor the device code it says on its
speaker with the SDK's recorded voice (`device_code.speech`) and logs. With a body, it wiggles its
antennas when asked to identify itself. Its manifest names this package (`software`): given an updater,
a person updates it from Nestor.
"""

import dataclasses
from collections.abc import Mapping
from pathlib import Path

from nestor_satellite import (
    EXPRESSION,
    HEAD_MOTION,
    IDENTIFY,
    AudioSink,
    AudioSource,
    Device,
    Manifest,
    Satellite,
    Software,
    TokenStore,
    Updater,
    VoiceActivity,
    WakeWord,
)

from nestor_reachy.animator import Animator
from nestor_reachy.robot import SafeRobot

MODEL = "reachy-mini"
BRAND = "pollen-robotics"
DISTRIBUTION = "nestor-reachy"


def manifest(room: str, *, device_id: str | None = None, body: bool = True) -> Manifest:
    device = Device(device_id or f"reachy-{room}", MODEL, room, BRAND)
    motion = (EXPRESSION, HEAD_MOTION, IDENTIFY) if body else ()
    return dataclasses.replace(Manifest.of(device, *motion), software=Software.of(DISTRIBUTION))


class ReachySatellite:
    """`run` animates the robot and stays connected to the core until cancelled; when it returns, the robot's head
    lies down and its motors are off."""

    def __init__(
        self,
        core: str | None,
        room: str,
        *,
        robot: SafeRobot | None,
        tokens: TokenStore | Path | str,
        source: AudioSource | None = None,
        sink: AudioSink | None = None,
        wake_word: WakeWord | None = None,
        vad: VoiceActivity | None = None,
        device_id: str | None = None,
        enrollment: str | None = None,
        locale: str | None = None,
        updater: Updater | None = None,
        environ: Mapping[str, str] | None = None,
        poll_s: float = 1.0,
        sleep_after_s: float = 300.0,
    ) -> None:
        """`core` may be `None` when a pairing URI says where it is; `enrollment` is a pairing URI or an
        enrollment code (by default `NESTOR_PAIRING_URI`, else `NESTOR_PAIRING_CODE`, from `environ`). Asleep for
        `sleep_after_s`, the robot lies down and turns its motors off."""
        self._robot = robot
        self.animator = Animator(robot, sleep_after_s=sleep_after_s) if robot is not None else None
        self.satellite = Satellite(
            core,
            manifest(room, device_id=device_id, body=robot is not None),
            tokens=tokens if isinstance(tokens, TokenStore) else TokenStore(tokens),
            body=self.animator,
            source=source,
            sink=sink,
            wake_word=wake_word,
            vad=vad,
            enrollment=enrollment,
            locale=locale,
            updater=updater,
            environ=environ,
            poll_s=poll_s,
        )

    def halt(self) -> None:
        """Emergency stop (P4): the motors off at once, until the program starts again; it still speaks and listens."""
        if self._robot is not None:
            self._robot.halt()

    async def run(self) -> None:
        if self.animator is not None:
            await self.animator.start()
        try:
            await self.satellite.run()
        finally:
            if self.animator is not None:
                await self.animator.close()
