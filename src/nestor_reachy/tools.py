"""What the assistant can do with the robot's body (`device.tools`): offered to the model in the conversations that go
through this robot, each a move the people in the room see. Every move is a target of the animator, through
`SafeRobot` like any other (limits, speeds, emergency stop): a tool asks for a gesture, never drives a motor. A call
returns once the move has been shown, or fails when it could not be shown to its end (motors off, link lost,
another move in its place).
"""

from typing import Any

from nestor_satellite import Expression, Risk, Tools

from nestor_reachy.animator import Animator
from nestor_reachy.pose import Direction, Gesture

ROBOT = (
    "You are also present in this room as a small desk robot (a Reachy Mini): a head with two eyes that can turn, "
    "tilt and nod, and two antennas. The people here see it. "
)


def body_tools(animator: Animator) -> Tools:
    tools = Tools()

    @tools.tool(
        ROBOT + "Nod its head, as a visible yes or to agree, without saying a word.",
        risk=Risk.WRITE,
    )
    async def nod(arguments: dict[str, Any]) -> str:
        await animator.show(Gesture.NOD)
        return "The robot nodded."

    @tools.tool(
        ROBOT + "Shake its head from side to side, as a visible no, without saying a word.",
        risk=Risk.WRITE,
    )
    async def shake_head(arguments: dict[str, Any]) -> str:
        await animator.show(Gesture.SHAKE)
        return "The robot shook its head."

    @tools.tool(
        ROBOT + "Show an emotion with its head and antennas for a moment, to go with what you say: joy (a laugh), "
        "excited, thoughtful, sigh (disappointed or tired), whisper (a secret), ahem (clearing its throat).",
        risk=Risk.WRITE,
        parameters={
            "type": "object",
            "properties": {"emotion": {"type": "string", "enum": [e.value for e in Expression]}},
            "required": ["emotion"],
            "additionalProperties": False,
        },
    )
    async def emote(arguments: dict[str, Any]) -> str:
        await animator.show(Expression(arguments["emotion"]))
        return f"The robot showed {arguments['emotion']}."

    @tools.tool(
        ROBOT + "Turn its head toward a direction for a few seconds, then back to whoever speaks: to point at "
        "something with its gaze, or to look up or down. Left and right are the robot's own, the opposite of the "
        "left and right of a person facing it.",
        risk=Risk.WRITE,
        parameters={
            "type": "object",
            "properties": {"direction": {"type": "string", "enum": [d.value for d in Direction]}},
            "required": ["direction"],
            "additionalProperties": False,
        },
    )
    async def look_toward(arguments: dict[str, Any]) -> str:
        await animator.show(Direction(arguments["direction"]))
        return f"The robot looked {arguments['direction']}."

    return tools
