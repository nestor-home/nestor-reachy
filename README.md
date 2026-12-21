# nestor-reachy

[Reachy Mini](https://www.pollen-robotics.com/reachy-mini/) as a satellite of
[Nestor](https://github.com/nestor-home/nestor): the assistant speaks and listens through it, and
its head and antennas follow the conversation: asleep, woken, listening, thinking, speaking, nodding on
each word, laughing when the voice laughs. Built on [nestor-satellite](https://github.com/nestor-home/nestor-satellite-python).

It drives the robot through the Reachy Mini daemon (`--daemon`, `http://127.0.0.1:8000` by default:
on a Reachy Mini Wireless, run it on the robot). Without a daemon it is a voice satellite, without a body.

```bash
pip install "nestor-reachy[reachy,audio]"
nestor-reachy run --room salon --pairing-uri "nestor+http://nestor.local:8471/?code=K7QF2M9X"
```

No robot at hand: the SDK's simulator serves the same API, and the driver cannot tell them apart.

```bash
pip install "reachy-mini[mujoco]"
reachy-mini-daemon --sim --headless &
```

## Waking

The microphone goes to Nestor only once the robot is woken; asleep, it sends silence. It wakes on
the household's word, which Nestor gives it with its variants and sensitivity, heard on the device:
by the model trained for the word when one was added in Nestor (format `livekit-v2`), otherwise by
sherpa-onnx keyword spotting. Its voice activity (Silero VAD) tells Nestor when people speak in the
room without sending a sound.

| State | The robot |
|---|---|
| At rest | head lowered, antennas down and still |
| In use | head up and antennas flicking up at once: woken (the microphone already goes to Nestor), in a call, watched through its camera, taking a picture, or moving for the assistant |
| Listening, thinking, speaking | as Nestor says, in use or not (Nestor can speak to a robot at rest) |
| Heard, at work on it | a tilt of the head, antennas lifted, with the SDK's soft note (`--no-heard-cue`: the gesture alone) |
| A quick action done | a short nod, with the SDK's rising chime, instead of a spoken answer |
| No answer | a shake of the head, with the SDK's two low notes, and no words |

```bash
nestor-reachy run --room salon --wake-word Reachy --wake-variants Ritchie   # only until Nestor gives its word
nestor-reachy run --room bureau --enter-to-talk   # also an empty line wakes it, another cuts it off
```

`--wake-word`, `--wake-variants` and `--wake-sensitivity` apply only before pairing: once paired, the
word is the household's. The Reachy Mini has no button of its own to wake it.

## Moving for the assistant

In the conversations that go through it, the assistant has one tool to move the robot, `emote`:
yes (a nod), no (shaking its head), joy, excited, thoughtful, sigh, whisper or ahem. Its description
tells the model it is a small robot in the room. The robot already looks at whoever speaks, and its
volume is the SDK's own `volume` tool. Each move is a target like any other: within the same limits
and speeds, and stopped by the emergency stop. A move answers once it has been shown, or fails when
it could not be shown to its end: motors off, link lost, or another move in its place.

## Looking at who speaks

Awake, the head turns toward the voice, from the direction of arrival of the robot's microphone
array, then settles on the speaker's face when it has a camera (`--camera`). The faces are found on
the robot (Pollen's YuNet detector, fetched once from Hugging Face); no image or sound leaves it for
this. The head only turns (the body never does), within its usual limits and speed: it waits for a
few readings that agree, ignores small changes, and keeps looking where the voice was when it stops.
While it speaks, it does not follow voices (its own comes from its speaker). Asleep, it reads nothing
and looks ahead. Without the array (the simulator, or the driver on another machine than the
robot's USB), the head keeps its usual attitudes.

## Camera

With `--camera`, the head's camera becomes the satellite's: a person can watch it, take a still
picture and call with video from Nestor, and pairing QR codes can be shown to it. Its images leave the
robot only in the sessions Nestor opens. The daemon then keeps the camera and the sound card instead
of releasing them; without `--camera`, the driver never reads the camera. A camera that gives no
image (the headless simulator renders none) is left out, and the satellite runs without it.

```bash
nestor-reachy run --room salon --camera --input-device "Reachy Mini Audio" --output-device "Reachy Mini Audio"
```

## On the Reachy Mini

The robot's microphone array and speaker are one USB sound card, **Reachy Mini Audio**: on the Lite,
it appears on the computer the robot is plugged into; on the Wireless, on its own Raspberry Pi, where
the Reachy SDK shares it through ALSA (`~/.asoundrc`: `reachymini_audio_src`, `reachymini_audio_sink`).
The driver uses the system's default devices unless told otherwise: list them, then name the robot's.

```bash
python -m sounddevice                                         # the PortAudio devices, by index and name
nestor-reachy run --room salon --input-device "Reachy Mini Audio" --output-device "Reachy Mini Audio" -v
```

## Pairing

Reachy has a speaker and no screen. The simplest is an **enrollment code**: add a satellite in the
Nestor admin with the provisioning method (`enrollment.provisioning`), and give the robot the
pairing URI it returns, by flag or in its environment:

```bash
NESTOR_PAIRING_URI="nestor+http://nestor.local:8471/?code=K7QF2M9X" nestor-reachy run --room salon
nestor-reachy run --core http://nestor.local:8471 --room salon --pairing-code K7QF-2M9X
```

Without one, it says a six-digit device code on its speaker, twice, digit by digit, with the SDK's
recorded voice (`device_code.speech`, offline), and logs it: type it in the admin. The token is then kept in
`~/.config/nestor-reachy/reachy-<room>.json` and later runs reconnect with it
(`nestor-reachy run --core http://nestor.local:8471 --room salon`). To tell robots apart, the admin
can ask one to identify itself: it wiggles its antennas for two seconds, while it waits to be paired
or once connected.

With `--managed`, a person can update the robot from the admin. It installs the newer `nestor-reachy`
from PyPI into the environment it runs from, then starts again with the same command. Run it under a
service manager all the same.

## Motors

Safety lives on the device:

- every target is clamped to the motion limits and moves no faster than 60°/s, 30 mm/s and 4 rad/s
  for the antennas (woken with its motors on, the head comes up in about 0.3 s);
- started, the motors turn on and the head goes to rest from wherever it is, in 2 s or longer when the
  way is long, without turning the body; stopped (Ctrl-C, SIGTERM, a crash, a lost connection), it lies
  down on the body the same way (about 3 s from rest), then the motors turn off, even when lying down
  failed; a second Ctrl-C or SIGTERM turns them off at once;
- the head returns to rest when the link to the core drops or nothing is heard from it for two seconds;
- asleep for `--sleep-after` minutes (5 by default), it lies down and turns its motors off; woken,
  they turn on and the head rises in about 3 s, while the microphone already goes to Nestor.

`nestor-reachy stop` (or SIGQUIT to the driver) is the emergency stop: the motors turn off at once,
without a motion, until the driver starts again. It tells the drivers of that daemon run by the same
user (each lists itself in the temporary directory while it runs), then asks the
daemon, so it works even when a driver hangs. A driver run by another user is not told: it would turn
the motors on again at its next rise. The daemon's dashboard (port 8000) and the power button stay
independent ways to stop the robot.

```bash
nestor-reachy run --room salon --input-device "Reachy Mini Audio" --output-device "Reachy Mini Audio"
nestor-reachy stop
```

The simulator has no torque: motors going limp show only on the robot.

## Development

The tests use the Nestor server's conformance suite (`nestor-home`, a pinned dev dependency) and
the SDK, both from PyPI. To test against local checkouts instead:
`uv run --with-editable ../nestor-satellite-python --with-editable ../nestor pytest`.

```bash
uv sync
uv run lefthook install      # pre-push: ruff, ty and the lock on the pushed files
uv run ruff check && uv run ruff format --check && uv run ty check && uv run pytest
uv run --no-dev --group live --extra reachy pytest -m live tests/live   # with a daemon running (robot or simulator)
```

## License

MIT
