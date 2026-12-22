"""The motors behind a small port, and the only way to reach them: `SafeRobot` holds the motor safety policy.

- P1. Every target is clamped to `Limits`, the robot's range axis by axis, then brought back within the head's
  reach as a whole when it is not (`Robot.reaches`, the SDK's own kinematics: the Stewart platform couples its
  axes, and the daemon would only log a pose it cannot reach and leave the head where it was). It is never sent as a
  jump: the SDK sends a target to the motors as it is, without moving through the way, so a target that jumps (one
  move replacing another, a frame late) is joined in minimum jerk (`motion.Joiner`), and nothing moves faster than
  `CEILING`, what the motors can do.
- P2. Started, the motors are turned on (the SDK pins their targets to the present pose first), then the head goes
  from where it is to rest in minimum jerk in `SOFT_S`, wherever a hand left it. The body is never turned.
- P3. Closed (end of the program, a stop signal, a caught crash), the head lies down in the SDK's sleep pose in
  `SOFT_S`, as in P2, then the motors are turned off, even when lying down failed: the robot is
  limp and can be handled. The daemon turns the motors on when it starts: until they are off, they may be on.
- P4. `halt` turns the motors off at once, with no motion; nothing turns them on again until the program restarts,
  not even a command that was in flight when it came.
- P5. `rest` lays the head down and turns the motors off; `start` raises it again as in P2. No target is sent
  before the head has risen. `perk` turns on the antennas alone, the head left lying: they move at once, under
  P1, while the head waits for `start`.

The head's senses come with the connection: the microphone array's direction of arrival and its steerable beams
(`ArrayEars`, whenever the array answers on this machine's USB), and with `camera`, the camera as the daemon serves
it (`HeadCamera`, the robot's or the simulator's render) and the faces found in it by Pollen's YuNet detector
(`HeadEyes`), on the device. A sense that gives nothing is left out, logged once: the satellite runs without it. So
are Pollen's recorded emotions (`pollen-robotics/reachy-mini-emotions-library`): the ones chosen (`RECORDED`), alone,
from the Hugging Face cache the daemon fills, else downloaded once, in the background (the satellite does not wait for
them), then play as recorded when within `LIMITS` (`pose.recorded`), in place of drawn expressions.

The `reachy-mini` SDK (extra `reachy`) is imported only when connecting.
"""

import asyncio
import contextlib
import json
import logging
import math
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from xml.etree import ElementTree

import httpx
from nestor_satellite import Camera, Expression, Frame, PixelFormat

from nestor_reachy.gaze import Ears, Eyes
from nestor_reachy.motion import Joiner
from nestor_reachy.pose import CLIP_HZ, EXPRESSIONS, REST, Clip, Pose, Sound, lerp, recorded

logger = logging.getLogger(__name__)

DAEMON = "http://127.0.0.1:8000"
ANTENNA_MOTORS = ("right_antenna", "left_antenna")  # the SDK's names for them
SOFT_S = 2.0  # P2, P3: the time the head takes to rise to rest or to lie down
STALL_S = 0.1  # P1: a frame later than this is a jump, joined
REACH_STEPS = 6  # P1: a pose out of reach is brought back to within 1/64 of the way to it
FRAME_WAIT_S = 3.0  # the camera gives an image within this, or it gives none
DETECT_WIDTH = 320  # faces are looked for in an image about this wide (the detector's cost grows with it)
# Pollen's recorded emotions played for an expression, one where one truly matches (none whispers or clears its
# throat: those stay drawn). Each plays its head and antennas as recorded; the body's yaw (up to 9° in these) is left
# out, as the body never turns.
RECORDED = {
    Expression.JOY: "laughing2",  # a light laugh
    Expression.EXCITED: "enthusiastic2",  # excitement for good news
    Expression.THOUGHTFUL: "thoughtful2",  # looking up for an idea
    Expression.SIGH: "resigned1",  # a sad yes, a grumpy "OK"
}
BEAM_SPREAD_DEG = 10.0  # the two fixed beams, either side of the person: one hears them as they move a little


class Robot(ABC):
    """The motors as the SDK drives them; calls block until done and raise when the robot is lost."""

    @abstractmethod
    async def present(self) -> Pose:
        """Where the head and antennas are now, motors on or off."""

    @abstractmethod
    def reaches(self, pose: Pose) -> bool:
        """Whether the head can take `pose` as a whole, the body facing ahead; quick enough for every frame."""

    @abstractmethod
    async def set_target(self, pose: Pose, *, head: bool = True) -> None:
        """Send a head and antennas target, reached at once; the antennas' alone when not `head`."""

    @abstractmethod
    async def goto(self, pose: Pose, duration_s: float) -> None:
        """Move to `pose` in `duration_s`, in minimum jerk, without turning the body."""

    @abstractmethod
    async def lie_down(self, duration_s: float, *, head: bool = True) -> None:
        """Move to the SDK's sleep pose in `duration_s`, in minimum jerk, without turning the body; the antennas
        alone when not `head`."""

    @abstractmethod
    async def torque(self, on: bool, *, head: bool = True) -> None:
        """Turn the motors on or off (on, they first hold the present pose); the antennas' alone when not `head`."""

    @abstractmethod
    async def close(self) -> None:
        """Release the connection."""


class SafeRobot:
    """Whatever computed the pose, the motors never get a target beyond `LIMITS` or out of reach, a jump, nor one
    faster than `CEILING`.

    Every command goes through `_command`, one at a time and in order: it is carried out to the end even when its
    caller is cancelled (a motion half sent would leave the motors on), and once halted none is sent; one that was in
    flight when the halt came is followed by the motors off again."""

    def __init__(self, robot: Robot, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._robot, self._clock = robot, clock
        self._joiner: Joiner | None = None  # what was last sent, while the motors hold it
        self._reached = REST  # the last target within reach
        self._head = False  # the head's motors hold the targets too, not only the antennas'
        self._sent_at = 0.0
        self._powered = True  # the motors may be on: not yet turned off (the daemon turns them on when it starts)
        self._turn = asyncio.Lock()  # one command at a time, in the order asked
        self._commands: set[asyncio.Task[Any]] = set()  # carried out even when their callers are gone
        self._halting: asyncio.Future[None] | None = None
        self.halted = False

    @property
    def holding(self) -> bool:
        """The motors are on and hold the last target, the head's included: the next one is sent at once."""
        return self._joiner is not None and self._head

    @property
    def perked(self) -> bool:
        """The antennas alone are on (`perk`): they follow the targets, the head lies where it is."""
        return self._joiner is not None and not self._head

    async def start(self) -> None:
        """P2: the motors on, then the head from where it is to rest, softly."""
        self._powered = True  # from the moment it is asked: a soft stop then turns them off, whatever came next
        await self._command(lambda: self._robot.torque(True))
        await self._command(lambda: self._robot.goto(REST, SOFT_S))
        self._hold(REST, head=True)

    async def perk(self) -> None:
        """P5: the antennas' motors on, the head's left off where it lies; quick, as nothing heavy moves."""
        self._powered = True
        present = await self._command(self._robot.present)
        await self._command(lambda: self._robot.torque(True, head=False))
        if present is not None:
            self._hold(present, head=False)

    def _hold(self, at: Pose, *, head: bool) -> None:
        if not self.halted:
            self._joiner, self._head, self._sent_at, self._reached = Joiner(at), head, self._clock(), at

    async def set_target(self, pose: Pose) -> None:
        """P1; nothing is sent until `start` has raised the head (P2, P5), the antennas' alone once `perk`ed."""
        joiner = self._joiner
        if joiner is None:
            return
        now, sent = self._clock(), joiner.sent
        wanted = pose.clamped()
        wanted = self._within_reach(wanted) if self._head else replace(sent, antennas=wanted.antennas)
        step = joiner.step(wanted, min(now - self._sent_at, STALL_S))
        self._sent_at = now
        if step != sent:
            head = self._head
            await self._command(lambda: self._robot.set_target(step, head=head))

    def _within_reach(self, wanted: Pose) -> Pose:
        """`wanted`, or the farthest pose within reach on the way to it from the last one within reach."""
        if not self._robot.reaches(wanted):
            reached, low, high = self._reached, 0.0, 1.0
            for _ in range(REACH_STEPS):
                middle = (low + high) / 2
                low, high = (middle, high) if self._robot.reaches(lerp(reached, wanted, middle)) else (low, middle)
            wanted = lerp(reached, wanted, low)
        self._reached = wanted
        return wanted

    async def rest(self) -> None:
        """P3, P5: the head (or the antennas alone, `perk`ed) lies down softly, then the motors are off."""
        head = self._head or self._joiner is None
        self._joiner, self._head = None, False
        if not self._powered:
            return
        try:
            await self._command(lambda: self._robot.lie_down(SOFT_S, head=head))
        finally:  # lying down failed or not, the motors go off
            await self._command(lambda: self._robot.torque(False))
            if not self.halted:
                self._powered = False

    def halt(self) -> None:
        """P4: the motors off now, without a motion, for good. Latched at once: nothing is sent after this call."""
        if not self.halted:
            self.halted, self._joiner = True, None
            self._halting = asyncio.ensure_future(self._robot.torque(False))

    async def close(self) -> None:
        """P3, then the connection released; a lost robot is released all the same."""
        with contextlib.suppress(Exception):
            await self.rest()
        if self._halting is not None:
            await asyncio.gather(self._halting, return_exceptions=True)
        await self._robot.close()

    async def _command[T](self, send: Callable[[], Awaitable[T]]) -> T | None:
        """Send one command after those asked before, to its end; what it returned, or `None` once halted."""
        command = asyncio.ensure_future(self._in_turn(send))
        self._commands.add(command)
        command.add_done_callback(self._commands.discard)
        return await asyncio.shield(command)

    async def _in_turn[T](self, send: Callable[[], Awaitable[T]]) -> T | None:
        async with self._turn:
            if self.halted:
                return None
            try:
                result = await send()
            finally:
                if self.halted:  # the halt came while this was being sent: it wins
                    await self._robot.torque(False)
            return None if self.halted else result


class ReachyMiniRobot(Robot):
    """A `reachy_mini.ReachyMini` connection; calls block, so they run in a thread."""

    def __init__(self, mini: Any) -> None:
        from reachy_mini.kinematics import AnalyticalKinematics
        from reachy_mini.utils.constants import URDF_ROOT_PATH

        self._mini = mini
        # The daemon's own kinematics (its default engine), the body facing ahead as the driver keeps it.
        self._kinematics = AnalyticalKinematics(automatic_body_yaw=False)
        self._ranges = _stewart_ranges(f"{URDF_ROOT_PATH}/robot.urdf")

    def reaches(self, pose: Pose) -> bool:
        joints = self._kinematics.ik(_head(pose), body_yaw=0.0)[1:]
        return all(low <= joint <= high for joint, (low, high) in zip(joints, self._ranges, strict=True))

    async def present(self) -> Pose:
        def read() -> Pose:
            return pose_of(self._mini.get_current_head_pose(), self._mini.get_present_antenna_joint_positions())

        return await asyncio.to_thread(read)

    async def set_target(self, pose: Pose, *, head: bool = True) -> None:
        await asyncio.to_thread(lambda: self._mini.set_target(head=_head(pose) if head else None,
                                                              antennas=list(pose.antennas)))  # fmt: skip

    async def goto(self, pose: Pose, duration_s: float) -> None:
        await asyncio.to_thread(self._mini.goto_target, head=_head(pose), antennas=list(pose.antennas),
                                duration=duration_s, body_yaw=None)  # fmt: skip

    async def lie_down(self, duration_s: float, *, head: bool = True) -> None:
        from reachy_mini.reachy_mini import SLEEP_ANTENNAS_JOINT_POSITIONS, SLEEP_HEAD_POSE

        await asyncio.to_thread(self._mini.goto_target, head=SLEEP_HEAD_POSE if head else None,
                                antennas=SLEEP_ANTENNAS_JOINT_POSITIONS, duration=duration_s,
                                body_yaw=None)  # fmt: skip

    async def torque(self, on: bool, *, head: bool = True) -> None:
        ids = None if head else list(ANTENNA_MOTORS)
        await asyncio.to_thread(self._mini.enable_motors if on else self._mini.disable_motors, ids)

    async def close(self) -> None:
        with contextlib.suppress(Exception):
            await asyncio.to_thread(self._mini.__exit__, None, None, None)


def _stewart_ranges(urdf: str) -> list[tuple[float, float]]:
    """The ranges of the head's six motors (radians, as the kinematics give them), from the SDK's description of the
    robot: the limits Pollen measured on it (also in its `hardware_config.yaml`)."""
    limits = {joint.get("name"): joint.find("limit") for joint in ElementTree.parse(urdf).getroot().iter("joint")}
    ranges = []
    for i in range(1, 7):
        limit = limits[f"stewart_{i}"]
        assert limit is not None, f"stewart_{i} has no range"
        ranges.append((float(limit.get("lower", "nan")), float(limit.get("upper", "nan"))))
    return ranges


def pose_of(head: Any, antennas: Any) -> Pose:
    """A `Pose` from the SDK's 4x4 head pose (rotated as `create_head_pose` does, in metres) and antenna joints."""
    roll = math.atan2(head[2][1], head[2][2])
    pitch = -math.asin(max(-1.0, min(1.0, head[2][0])))
    yaw = math.atan2(head[1][0], head[0][0])
    x, y, z = (float(head[i][3]) * 1000 for i in range(3))
    right, left = antennas
    return Pose(*map(math.degrees, (roll, pitch, yaw)), z, (float(right), float(left)), x, y)


def _head(pose: Pose) -> Any:
    from reachy_mini.utils import create_head_pose

    return create_head_pose(x=pose.x, y=pose.y, z=pose.z, roll=pose.roll, pitch=pose.pitch, yaw=pose.yaw, mm=True,
                            degrees=True)  # fmt: skip


@dataclass(frozen=True, slots=True)
class Reachy:
    """A connected Reachy Mini: its motors, those of its head's senses that answer, and its expressions (drawn, each
    replaced by Pollen's recording once it is loaded)."""

    robot: SafeRobot
    camera: Camera | None  # for the satellite: filmed only in the sessions Nestor opens
    ears: Ears | None
    eyes: Eyes | None
    expressions: Mapping[Expression, Clip]


class ArrayEars(Ears):
    """The head's microphone array (`reachy_mini.media.audio_doa.AudioDoA`): its direction of arrival, an angle from
    0 (its left) through pi/2 (ahead) to pi (its right), and whether it hears speech; and its two fixed beams, steered
    toward a direction with speech gating on (only the beam that hears speech passes), or left to the array's own
    choice (free mode). One USB exchange at a time.

    The fixed beams' azimuths are taken in the direction of arrival's frame. Pollen and XMOS do not say so, and the
    readings at rest do not tell: only the robot can confirm it (`AEC_AZIMUTH_VALUES` and `AEC_SPENERGY_VALUES` read
    while a person speaks from a known side)."""

    def __init__(self, doa: Any) -> None:
        self._doa = doa
        self._usb = threading.Lock()
        self._failed = False
        self._unsteered = False
        self._set = False  # the beams' elevation and gating are written (they stay until the array restarts)
        self._on = False

    async def voice(self) -> float | None:
        try:
            reading = await asyncio.to_thread(self._locked, self._doa.get_DoA)
        except Exception as error:
            if not self._failed:
                self._failed = True
                logger.warning("the microphone array gives no direction (%s): the head does not follow it", error)
            return None
        if reading is None or not reading[1]:
            return None
        return 90.0 - math.degrees(reading[0])

    async def focus(self, direction: float) -> None:
        """Only what changed is written: the azimuths, the rest once (and the beams on again after `unfocus`)."""
        azimuth, spread = math.radians(90.0 - direction), math.radians(BEAM_SPREAD_DEG)
        parameters = [("AEC_FIXEDBEAMSAZIMUTH_VALUES", [azimuth - spread, azimuth + spread])]
        if not self._set:
            parameters += [("AEC_FIXEDBEAMSELEVATION_VALUES", [0.0, 0.0]), ("AEC_FIXEDBEAMSGATING", [1.0])]
        if not self._on:
            parameters.append(("AEC_FIXEDBEAMSONOFF", [1.0]))
        if await self._write(*parameters):
            self._set = self._on = True

    async def unfocus(self) -> None:
        if await self._write(("AEC_FIXEDBEAMSONOFF", [0.0])):
            self._on = False

    async def close(self) -> None:
        await asyncio.to_thread(self._locked, self._doa.close)

    async def _write(self, *parameters: tuple[str, list[float]]) -> bool:
        def write() -> None:
            for name, values in parameters:
                self._doa.respeaker.write(name, values)

        try:
            await asyncio.to_thread(self._locked, write)
        except Exception as error:
            if not self._unsteered:
                self._unsteered = True
                logger.warning("the microphone array's beams cannot be steered (%s): it listens all around", error)
            return False
        return True

    def _locked[T](self, call: Callable[[], T]) -> T:
        with self._usb:
            return call()


class HeadCamera(Camera):
    """The head's camera as the daemon serves it (`ReachyMini.media`), BGR images; one read at a time, shared with
    `HeadEyes`. The daemon owns the camera: starting and closing leave it as it is."""

    def __init__(self, media: Any) -> None:
        self._media = media
        self._reading = threading.Lock()

    def grab(self) -> Any:
        """The latest image (a BGR numpy array), or `None`; blocks."""
        with self._reading:
            return self._media.get_frame()

    async def image(self) -> Any:
        """The next image, or `None` when none comes within `FRAME_WAIT_S`."""
        deadline = time.monotonic() + FRAME_WAIT_S
        while (image := await asyncio.to_thread(self.grab)) is None and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        return image

    async def read(self) -> Frame:
        image = await self.image()
        if image is None:
            raise EOFError("the camera gives no image")
        height, width = image.shape[:2]
        return Frame(width, height, image.tobytes(), PixelFormat.BGR)


class HeadEyes(Eyes):
    """Faces found by `detector` (Pollen's YuNet) in the head camera's latest image, on the device. Each is placed by
    its nose, through the camera's intrinsics `camera_matrix()` (pixels; `None` when unknown)."""

    def __init__(self, camera: HeadCamera, detector: Any, camera_matrix: Callable[[], Any]) -> None:
        self._camera, self._detector, self._camera_matrix = camera, detector, camera_matrix
        self._failed = False

    async def faces(self) -> list[tuple[float, float]]:
        try:
            return await asyncio.to_thread(self._find)
        except Exception as error:
            if not self._failed:
                self._failed = True
                logger.warning("no face found in the camera's images (%s): the head follows the voice only", error)
            return []

    def _find(self) -> list[tuple[float, float]]:
        image, matrix = self._camera.grab(), self._camera_matrix()
        if image is None or matrix is None:
            return []
        step = max(1, image.shape[1] // DETECT_WIDTH)
        return [bearing(face.nose[0] * step, face.nose[1] * step, matrix)
                for face in self._detector.detect(image[::step, ::step])]  # fmt: skip


def bearing(u: float, v: float, camera_matrix: Any) -> tuple[float, float]:
    """The (yaw, pitch) in degrees of pixel (`u`, `v`) from the camera's axis (yaw positive: left; pitch positive:
    below), through its intrinsics [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]."""
    (fx, _, cx), (_, fy, cy) = camera_matrix[0], camera_matrix[1]
    return -math.degrees(math.atan((u - cx) / fx)), math.degrees(math.atan((v - cy) / fy))


async def connect(url: str = DAEMON, *, camera: bool = False) -> Reachy | None:
    """The Reachy Mini behind its daemon (the robot's, or the SDK's simulator: the same API), or `None` (logged): no
    daemon, or the SDK missing. Without a body, the satellite still speaks and listens.

    Without `camera`, the daemon releases the camera and the sound card (the satellite's microphone and speaker use
    it). With it, the daemon keeps them and serves the camera's images."""
    try:
        async with httpx.AsyncClient(base_url=url, timeout=2) as http:
            (await http.get("/api/daemon/status")).raise_for_status()
            if camera:  # released by an earlier run without a camera: the daemon takes it back
                with contextlib.suppress(httpx.HTTPError):
                    await http.post("/api/media/acquire", timeout=10)
    except httpx.HTTPError:
        logger.warning("no Reachy Mini daemon at %s: running without a body", url)
        return None
    try:
        from reachy_mini import ReachyMini
    except ImportError:
        logger.warning("the reachy-mini SDK is missing (`pip install nestor-reachy[reachy]`): running without a body")
        return None
    daemon = urlsplit(url)
    try:
        mini = await asyncio.to_thread(
            ReachyMini, host=daemon.hostname, port=daemon.port or 8000, connection_mode="localhost_only",
            spawn_daemon=False, media_backend="default" if camera else "no_media", automatic_body_yaw=False,
            timeout=5,
        )  # fmt: skip
    except Exception as error:
        logger.warning("could not connect to the Reachy Mini (%s): running without a body", error)
        return None
    expressions = dict(EXPRESSIONS)
    threading.Thread(target=_recorded, args=(expressions,), name="reachy emotions", daemon=True).start()
    ears, eyes, head = await asyncio.to_thread(_ears), None, HeadCamera(mini.media) if camera else None
    if head is not None and await head.image() is None:
        logger.warning("the Reachy Mini camera gives no image: running without a camera")
        head = None
    if head is not None:
        eyes = await asyncio.to_thread(_eyes, head, mini.media)
    return Reachy(SafeRobot(ReachyMiniRobot(mini)), head, ears, eyes, expressions)


def _ears() -> Ears | None:
    """The microphone array's direction of arrival, when the array answers on this machine's USB."""
    try:
        from reachy_mini.media.audio_doa import AudioDoA

        doa = AudioDoA()
    except Exception as error:
        logger.info("no microphone array direction (%s): the head does not turn toward voices", error)
        return None
    if not doa.available:
        logger.info("no microphone array direction: the head does not turn toward voices")
        return None
    return ArrayEars(doa)


def _eyes(head: HeadCamera, media: Any) -> Eyes | None:
    """Pollen's face detector over the head camera (its model is fetched once, then cached)."""
    try:
        from reachy_mini.vision.face_detector import FaceDetector

        detector = FaceDetector()
    except Exception as error:
        logger.warning("no face detector (%s): the head turns toward voices only", error)
        return None
    return HeadEyes(head, detector, lambda: media.camera.K if media.camera is not None else None)


def _recorded(expressions: dict[Expression, Clip]) -> None:
    """Pollen's recordings chosen (`RECORDED`) in `expressions`, over the drawn ones, as each is read: only their files
    (a move and its sound), from the cache, else downloaded. Without them, the drawn ones stay."""
    try:
        from huggingface_hub import snapshot_download
        from reachy_mini.motion.recorded_move import DEFAULT_EMOTIONS_DATASET, SOUND_EXTENSIONS, RecordedMove

        wanted = [f"{name}.*" for name in RECORDED.values()]
        try:
            folder = Path(snapshot_download(DEFAULT_EMOTIONS_DATASET, repo_type="dataset", token=False,
                                            allow_patterns=wanted, local_files_only=True))  # fmt: skip
            if not all((folder / f"{name}.json").exists() for name in RECORDED.values()):
                raise FileNotFoundError(folder)
        except Exception:  # not all cached: fetch these files alone
            folder = Path(snapshot_download(DEFAULT_EMOTIONS_DATASET, repo_type="dataset", token=False,
                                            allow_patterns=wanted))  # fmt: skip
    except Exception as error:
        logger.info("no recorded emotions (%s): the robot shows its drawn expressions", error)
        return
    for expression, name in RECORDED.items():
        try:
            move = RecordedMove(json.loads((folder / f"{name}.json").read_text()))
            sound = next((path for ext in SOUND_EXTENSIONS if (path := folder / f"{name}{ext}").exists()), None)
            samples = [
                pose_of(*move.evaluate(k / CLIP_HZ)[:2]) for k in range(math.ceil(move.timestamps[-1] * CLIP_HZ))
            ]
            clip = recorded(samples, _sound(sound))
        except Exception as error:
            logger.info("the recorded emotion %s cannot be read (%s): the drawn one stays", name, error)
            continue
        if clip is None:
            logger.info("the recorded emotion %s goes beyond the robot's limits: the drawn one stays", name)
        else:
            expressions[expression] = clip


def _sound(path: Any) -> Sound | None:
    """A sound file as 16-bit mono PCM, its channels mixed."""
    if path is None:
        return None
    import soundfile

    pcm, rate = soundfile.read(str(path), dtype="int16", always_2d=True)
    return Sound(pcm.mean(axis=1).astype("<i2").tobytes(), int(rate))


async def stop(url: str = DAEMON) -> bool:
    """P4 from outside: the daemon turns the motors off now, whatever drives them. Whether it did."""
    try:
        async with httpx.AsyncClient(base_url=url, timeout=2) as http:
            return (await http.post("/api/motors/set_mode/disabled")).is_success
    except httpx.HTTPError:
        return False
