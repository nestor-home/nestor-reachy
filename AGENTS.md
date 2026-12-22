# AGENTS.md

`nestor-reachy` drives a Reachy Mini as a Nestor satellite, on top of the `nestor-satellite` SDK.
This file is for coding agents: read it before changing anything.

## Commands

```bash
uv sync                      # dev group; the SDK and the server come from PyPI
uv run lefthook install      # pre-push: ruff, ty and the lock on the pushed files
uv run ruff check && uv run ruff format --check && uv run ty check && uv run pytest
uv run --no-dev --group live --extra reachy pytest -m live tests/live   # against a running daemon (robot or simulator)
```

All four must pass; CI runs them on Python 3.12 to 3.14. `pytest` measures branch coverage and fails
under 95 %. The `reachy` extra (the Reachy Mini SDK) and the `dev` group cannot share an environment
(websockets pins), which is why the live test has its own group. Manage dependencies with `uv add`
/ `uv remove` only, and commit `uv.lock`.

## Layout

```text
src/nestor_reachy/
├── pose.py       pure body language: stances, attitudes, the voice's sway, moves as clips (drawn in minimum
│                 jerk, Pollen's recordings as recorded), limits, paces and the motors' ceiling
├── motion.py     the slow layer's follower (paced, bounded acceleration), the joiner of jumps, the voice's loudness
├── gaze.py       Ears and Eyes ports, Gaze: the person who woke it, by voice then face, dead zones (pure)
├── animator.py   the satellite's Body: latest intents and what engages it (its stance), identify, the
│                 assistant's moves (`show`), 30 Hz loop, watchdog → rest, senses and beams only while awake
├── tools.py      the assistant's one tool (device.tools): emote (yes, no, an expression), through `show`
├── robot.py      Robot port, SafeRobot (the motor policy, P1 to P5, antennas alone), the Reachy Mini adapter, the
│                 head's senses (ArrayEars and its beams, HeadCamera, HeadEyes), Pollen's recordings, connect → Reachy, stop
├── driver.py     ReachySatellite: manifest (nestor.satellite/1) + SDK Satellite (with the head camera, its speaker
│                 telling the animator what it plays, the animator's sounds as cues) + animator
└── cli.py        nestor-reachy run (pairing, own wake word before pairing, enter-to-talk, camera, emergency stop,
                  audio devices) | stop
tests/            pose, gaze and safety units, conformance with the robot mocked, live/ against a running daemon
```

## Safety rules

1. **Every target goes through `SafeRobot`**, which clamps it to `LIMITS` (the robot's range, each value with its
   source), brings it back within the head's reach as a whole (`Robot.reaches`: the SDK's kinematics and the
   motors' ranges), joins it when it jumps and never sends it faster than `CEILING` (what the motors can do),
   whatever computed it. `SafeRobot` holds the
   whole motor policy (P1 to P5, in `robot.py`): no jump, soft start, soft stop, emergency stop, motors off
   after a while asleep.
2. **The watchdog is local.** The animation loop rests the robot when the link is down or the core
   has been silent for 2 s; it never waits for the network to decide. A move the core asked for through a
   tool counts as hearing from it while it is shown (the core waits for its result, silent; the tool's
   timeout bounds it): a lost link still rests the robot at once.
3. **One robot, one API.** The driver talks to the Reachy Mini daemon; the SDK's simulator serves the
   same API, and nothing in the driver tells them apart (no simulator branch, no flag). Never drive the
   motors outside `SafeRobot`.
4. **Losing the robot never stops the satellite**: it keeps speaking and listening without a body.
5. An intent never becomes a movement of a different kind (joy is never a displacement). A tool asks the animator
   for a move (`show`), never a motor: what the model calls goes through `pose` and `SafeRobot` like any intent.
6. **The senses stay on the device.** The gaze turns the head only (never the body), as an offset on the attitude,
   through `SafeRobot` like any target; faces are found on the device. The camera is read only with `--camera`:
   its images leave the device only in the media sessions the core opens, through the SDK.
7. **Identify moves the antennas only**, for `IDENTIFY_S`, clamped like any target: it is the one
   gesture allowed while the watchdog holds the head at rest (a device waiting to be paired has no
   link yet).
8. **No layer relies on `SafeRobot` to join or slow it.** Speed is not capped by us: the slow layer, the moves and
   the voice's sway are paced for how they look (`FOLLOW_PACE`, `GESTURE_PACE`), and together, frame after
   frame, never jump nor pass `CEILING`. A recording plays as recorded, or not at all when beyond `LIMITS`.

## Code conventions

- Python 3.12+, fully typed (`ty`), `ruff` with line length 120, English only.
- `pose.py` stays pure (no I/O, no clock): it is the robot's vocabulary and is tested exhaustively; `motion.py` holds
  state but no clock (the time is given to it).
- The `reachy_mini` SDK is imported only inside `robot.py`, lazily: everything else runs without it.
- Never import `nestor` (the server) from `src/`: it is a dev dependency for the conformance suite.
- Keep the repository lean: no new Markdown files.

## Tests

- Test behaviour, not implementation: one behaviour per test, named as a sentence.
- Tests run in random order (`pytest-randomly`, seed printed at the top): a test never relies on another. Replay
  an order with `pytest --randomly-seed=<seed>`.
- The robot is a recording double; the Reachy SDK is a fake module; time is an injected clock.
- Uncovered code is either tested for a real behaviour or deleted, never excluded.
