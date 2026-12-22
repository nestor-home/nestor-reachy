"""Reachy Mini as a Nestor satellite: its voice, attitude and expressions, with on-device safety."""

from nestor_reachy.animator import Animator
from nestor_reachy.driver import ReachySatellite, manifest
from nestor_reachy.gaze import Ears, Eyes, Gaze
from nestor_reachy.pose import CEILING, LIMITS, REST, Limits, Pose, Speeds, Vocabulary
from nestor_reachy.robot import Reachy, ReachyMiniRobot, Robot, SafeRobot, connect

__all__ = [
    "CEILING",
    "LIMITS",
    "REST",
    "Animator",
    "Ears",
    "Eyes",
    "Gaze",
    "Limits",
    "Pose",
    "Reachy",
    "ReachyMiniRobot",
    "ReachySatellite",
    "Robot",
    "SafeRobot",
    "Speeds",
    "Vocabulary",
    "connect",
    "manifest",
]
