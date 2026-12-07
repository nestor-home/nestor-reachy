# AGENTS.md

`nestor-reachy` drives a Reachy Mini as a Nestor satellite, on top of the `nestor-satellite` SDK.
This file is for coding agents: read it before changing anything.

## Commands

```bash
uv sync                      # dev group; the SDK and the server come from PyPI
uv run lefthook install      # pre-push: ruff, ty and the lock on the pushed files
uv run ruff check && uv run ruff format --check && uv run ty check && uv run pytest
uv run --no-dev --group live --extra reachy pytest -m live   # against the running MuJoCo twin
```

All four must pass; CI runs them on Python 3.12 to 3.14. `pytest` measures branch coverage and fails
under 95 %. The `reachy` extra (the Reachy Mini SDK) and the `dev` group cannot share an environment
(websockets pins), which is why the live test has its own group. Manage dependencies with `uv add`
/ `uv remove` only, and commit `uv.lock`.

## Layout

```text
src/nestor_reachy/
├── pose.py       pure body language: pose(behavior, t, waking, expression, beat) → Pose, identify wiggle, limits
├── animator.py   the satellite's Body: latest intents and waking state, identify, 30 Hz loop, watchdog → rest
├── robot.py      Robot port, SafeRobot (the motor policy, P1 to P6), the Reachy Mini adapter, connect, stop
├── driver.py     ReachySatellite: manifest (nestor.satellite/1) + SDK Satellite + animator
└── cli.py        nestor-reachy run (pairing, wake word, enter-to-talk, emergency stop, audio devices) | twin
tests/            pose and safety units, conformance with the robot mocked, live/ against the twin
```

## Safety rules

1. **Every target goes through `SafeRobot`**, which clamps it to `Limits` and moves it no faster than
   `Speeds`, whatever computed it. `SafeRobot` holds the whole motor policy (P1 to P5, in
   `robot.py`): bounded speed, soft start, soft stop, emergency stop, motors off after a while
   asleep. The twin goes through the same code.
2. **The watchdog is local.** The animation loop rests the robot when the link is down or the core
   has been silent for 2 s; it never waits for the network to decide.
3. **A physical robot moves only with `--motors`** (`connect(motors=True)`); without it, the Reachy is
   a voice satellite. The policy is validated on the MuJoCo twin (`pytest -m live`); its validation on
   the physical robot (P7: limits, wake speed, watchdog, soft stop, emergency stop, motors off asleep,
   a full night) is pending. Never drive the motors outside `SafeRobot`, nor without that consent.
4. **Losing the robot never stops the satellite**: it keeps speaking and listening without a body.
5. An intent never becomes a movement of a different kind (joy is never a displacement).
6. **Identify moves the antennas only**, for `IDENTIFY_S`, clamped like any target: it is the one
   gesture allowed while the watchdog holds the head at rest (a device waiting to be paired has no
   link yet).

## Code conventions

- Python 3.12+, fully typed (`ty`), `ruff` with line length 120, English only.
- `pose.py` stays pure (no I/O, no clock): it is the robot's vocabulary and is tested exhaustively.
- The `reachy_mini` SDK is imported only inside `robot.py`, lazily: everything else runs without it.
- Never import `nestor` (the server) from `src/`: it is a dev dependency for the conformance suite.
- Keep the repository lean: no new Markdown files.

## Tests

- Test behaviour, not implementation: one behaviour per test, named as a sentence.
- Tests run in random order (`pytest-randomly`, seed printed at the top): a test never relies on another. Replay
  an order with `pytest --randomly-seed=<seed>`.
- The robot is a recording double; the Reachy SDK is a fake module; time is an injected clock.
- Uncovered code is either tested for a real behaviour or deleted — never excluded.
