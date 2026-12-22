# nestor-reachy

[Reachy Mini](https://www.pollen-robotics.com/reachy-mini/) as a satellite of
[Nestor](https://github.com/nestor-home/nestor): the assistant speaks and listens through it, and
its head and antennas follow the conversation: asleep, glancing up when woken, attending to the person
when the exchange goes on, listening, thinking, swaying with its voice, laughing when the voice laughs. Built on [nestor-satellite](https://github.com/nestor-home/nestor-satellite-python).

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
| Woken | a silent glance: the antennas rise, the head barely lifts, through the answer and the listening after it; the microphone already goes to Nestor |
| No second turn | straight back to sleep; when its motors were off, the antennas fold and lose their power again at once |
| The conversation goes on | the head comes up and turns to the person who woke it (Nestor says when) |
| Anything else in use | head up: in a call, watched through its camera, taking a picture, or moving for the assistant |
| Listening, thinking, speaking | as Nestor says; while its voice plays, the head sways with it |
| Heard, at work on it; done; no answer | the SDK's short sounds, no gesture (`--no-heard-cue`: none while at work) |

```bash
nestor-reachy run --room salon --wake-word Reachy --wake-variants Ritchie   # only until Nestor gives its word
nestor-reachy run --room bureau --enter-to-talk   # also an empty line wakes it, another cuts it off
```

`--wake-word`, `--wake-variants` and `--wake-sensitivity` apply only before pairing: once paired, the
word is the household's. The Reachy Mini has no button of its own to wake it.

## Moving for the assistant

In the conversations that go through it, the assistant has one tool to move the robot, `emote`:
yes (a nod), no (shaking its head), joy, excited, thoughtful, sigh, whisper or ahem. Its description
tells the model it is a small robot in the room. The robot already turns to the person who woke it,
and its volume is the SDK's own `volume` tool. Each move is a target like any other: within the same limits,
and stopped by the emergency stop. A move answers once it has been shown, or fails when
it could not be shown to its end: motors off, link lost, or another move in its place.

The robot moves at the speed and over the range it allows: no limit of our own, only what its motors
can do and the head's range as the SDK documents and computes it. Every move goes from still back to
still, and a target that jumps (one move replacing another, a late frame, the first after waking) is
joined smoothly in 0.3 s, never sent as a jump. Joy, excited, thoughtful and sigh play Pollen's
recorded emotions
([reachy-mini-emotions-library](https://huggingface.co/datasets/pollen-robotics/reachy-mini-emotions-library),
only those four, from the cache the daemon fills, else downloaded once in the background) as recorded, at
their own speed and size: a light laugh, excitement for good news, looking up for an idea, a resigned "OK".
They play without their sounds: the assistant's voice always comes first. Only the body's turn in them is
left out, as the body never turns. Until they are loaded, without the library, and for whisper and ahem,
which no recording matches, the drawn moves play.

## Attending to the person

Woken, the robot places the person who woke it by the direction of arrival of its microphone array
(the word was just said, the request follows): within two seconds of the wake, or nobody is followed.
From then on, only that person: a voice close to them moves them (they walk), another voice elsewhere
(a television, someone else) turns nothing. The array listens toward them with its two fixed beams,
speech-gated, until it sleeps, then listens all around again. Once the conversation goes on, the head turns
to them, then onto their face when it has a camera (`--camera`), which looks for faces only while the
head's motors are on. The faces are found on the robot
(Pollen's YuNet detector, fetched once from Hugging Face); no image or sound leaves it for this. The
head turns up to 45° to either side (the body never turns). While its speaker plays (its voice, the
SDK's sounds), it does not follow voices. Asleep, it reads nothing and looks ahead. Without
the array (the simulator, or the driver on another machine than the robot's USB), the head keeps its
usual attitudes.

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

- every target is held within the robot's range: Pollen's documented limits (roll and pitch ±40°,
  yaw ±65° with the body facing ahead), then the head's reach as a whole, from the SDK's own
  kinematics and the motors' ranges (a pose out of reach is brought back to the farthest one on the
  way: the daemon would only log it and leave the head where it was); it is never sent as a jump nor
  faster than the motors can move;
- started, the motors turn on and the head goes to rest from wherever it is, in 2 s, without turning the body; stopped (Ctrl-C, SIGTERM, a crash, a lost connection), it lies
  down on the body the same way, then the motors turn off, even when lying down
  failed; a second Ctrl-C or SIGTERM turns them off at once;
- the head returns to rest when the link to the core drops or nothing is heard from it for two seconds;
- asleep for `--sleep-after` minutes (5 by default), it lies down and turns its motors off; woken,
  the antennas' motors alone turn on and the antennas rise at once, the head left lying; the head's
  turn on and it rises (about 3 s) only when the conversation goes on or something else needs it; otherwise
  the antennas fold and turn off again as soon as it sleeps.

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
