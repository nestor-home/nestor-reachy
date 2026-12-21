"""Reachy Mini as a satellite: the SDK's connection, with the animator as its body.

Without a robot (no daemon reachable), it is still a voice satellite: it then declares no motion. Its audio
capabilities follow from the microphone and the speaker it is given; it has no screen, so no text. Its microphone
goes to the core only once woken, by the household's word that the core gives and its `wake` engines hear on the
device (its own `wake_word` until then), or by `satellite.wake()`; its `vad` tells the core when people speak in the
room while it sleeps, without sending a sound. The body shows how far it turns to people: head lowered at rest; woken,
a glance (antennas up, the head barely lifted, a short sound); the head up once the conversation goes on or anything
else occupies it (a call, a person watching, a picture, a tool). It shows what became of a turn without a word: heard,
a tilt of the head; a quick action done, a nod, then straight back to sleep; no answer, a shake of the head; its
speaker plays the SDK's short sound for each of `cues`. While its voice plays, the head sways with it (the speaker
tells the body what it plays). With a body, the assistant can move it in the conversations that go through it
(`device.tools`: `emote`, a yes, a no or an emotion).

Reachy has a speaker and no screen: it is paired with an enrollment code (a pairing URI given in its
configuration, `NESTOR_PAIRING_URI` by default), or by typing in Nestor the device code it says on its
speaker with the SDK's recorded voice (`device_code.speech`) and logs. With a body, it wiggles its
antennas when asked to identify itself. Its manifest names this package (`software`): given an updater,
a person updates it from Nestor.

Given its head `camera`, it films in the sessions a person opens in Nestor and for still pictures (`video.capture`),
and reads pairing QR codes held up to it; no image leaves it otherwise. With `ears` (the microphone array's direction
of arrival and its beams), it attends to the person who woke it: the head turns to them, then onto their face with
`eyes`, and the array listens toward them until it sleeps.
"""

from collections.abc import Iterable, Mapping
from pathlib import Path

from nestor_satellite import (
    EXPRESSION,
    HEAD_MOTION,
    IDENTIFY,
    AudioSink,
    AudioSource,
    Camera,
    Capability,
    Device,
    Manifest,
    Meaning,
    Satellite,
    Software,
    TokenStore,
    Updater,
    VoiceActivity,
    WakeEngines,
    WakeSpec,
)

from nestor_reachy.animator import Animator
from nestor_reachy.gaze import Ears, Eyes
from nestor_reachy.pose import Vocabulary
from nestor_reachy.robot import SafeRobot
from nestor_reachy.tools import body_tools

MODEL = "reachy-mini"
BRAND = "pollen-robotics"
DISTRIBUTION = "nestor-reachy"


def manifest(room: str, *, device_id: str | None = None, body: bool = True) -> Manifest:
    device = Device(device_id or f"reachy-{room}", MODEL, room, BRAND)
    motion = tuple(map(Capability, (EXPRESSION, HEAD_MOTION, IDENTIFY))) if body else ()
    return Manifest(device, motion, software=Software.of(DISTRIBUTION))


class ReachySatellite:
    """`run` animates the robot and stays connected to the core until cancelled; when it returns, the robot's head
    lies down and its motors are off."""

    def __init__(
        self,
        core: str | None,
        room: str,
        *,
        robot: SafeRobot | None,
        camera: Camera | None = None,
        ears: Ears | None = None,
        eyes: Eyes | None = None,
        vocabulary: Vocabulary | None = None,
        tokens: TokenStore | Path | str,
        source: AudioSource | None = None,
        sink: AudioSink | None = None,
        cues: Iterable[Meaning] = tuple(Meaning),
        wake: WakeEngines | None = None,
        wake_word: WakeSpec | None = None,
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
        `sleep_after_s`, the robot lies down and turns its motors off. `ears` and `eyes` turn the head: without a
        robot, they are not read. `vocabulary`: its expressions and wake sound. `cues`: the acknowledgements its speaker
        plays a sound for (all by default)."""
        self._robot = robot
        self.animator = (
            Animator(robot, sleep_after_s=sleep_after_s, ears=ears, eyes=eyes, vocabulary=vocabulary,
                     cue=lambda pcm, rate: self.satellite.cue(pcm, rate))
            if robot is not None else None
        )  # fmt: skip
        self.satellite = Satellite(
            core,
            manifest(room, device_id=device_id, body=robot is not None),
            tokens=tokens if isinstance(tokens, TokenStore) else TokenStore(tokens),
            body=self.animator,
            source=source,
            sink=_Told(sink, self.animator) if sink is not None and self.animator is not None else sink,
            cues=cues,
            wake=wake,
            wake_word=wake_word,
            vad=vad,
            camera=camera,
            tools=body_tools(self.animator) if self.animator is not None else None,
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


class _Told(AudioSink):
    """The speaker, telling the body what it plays."""

    def __init__(self, sink: AudioSink, body: Animator) -> None:
        self.sample_rate = sink.sample_rate
        self._sink, self._body = sink, body

    async def start(self) -> None:
        await self._sink.start()

    async def close(self) -> None:
        await self._sink.close()

    async def write(self, pcm: bytes) -> None:
        self._body.played(pcm, self.sample_rate)
        await self._sink.write(pcm)
