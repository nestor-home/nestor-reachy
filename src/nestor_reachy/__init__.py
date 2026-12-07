"""Reachy Mini as a Nestor satellite: its voice, attitude and expressions, with on-device safety."""

from nestor_reachy.animator import Animator
from nestor_reachy.driver import ReachySatellite, manifest
from nestor_reachy.pose import LIMITS, REST, SLEEP, SPEEDS, Limits, Pose, Speeds, pose
from nestor_reachy.robot import ReachyMiniRobot, Robot, SafeRobot, connect

__all__ = [
    "LIMITS",
    "REST",
    "SLEEP",
    "SPEEDS",
    "Animator",
    "Limits",
    "Pose",
    "ReachyMiniRobot",
    "ReachySatellite",
    "Robot",
    "SafeRobot",
    "Speeds",
    "connect",
    "manifest",
    "pose",
]
