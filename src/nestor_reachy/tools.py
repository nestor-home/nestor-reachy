"""What the assistant can do with the robot's body (`device.tools`): offered to the model in the conversations that go
through this robot, one tool, `emote`, a move the people in the room see. The robot already turns to the person who woke
it once the conversation goes on (`gaze.py`) and its volume is the SDK's own tool: neither is offered here. Every move
is a target of the animator, through `SafeRobot` like any other (limits, reach, emergency stop): the tool asks for a
gesture, never drives a motor. A call returns once the move has been shown, or fails when it could not be shown to its
end (motors off, link lost, another move in its place).
"""

from typing import Any

from nestor_satellite import Expression, Risk, Tools

from nestor_reachy.animator import Animator, Shown
from nestor_reachy.pose import Gesture

ROBOT = (
    "You are also present in this room as a small desk robot (a Reachy Mini): a head with two eyes that can turn, "
    "tilt and nod, and two antennas. The people here see it. "
)

# What `emote` can show: a yes and a no with the head, then the expressions of the head and antennas.
EMOTIONS: dict[str, Shown] = {"yes": Gesture.NOD, "no": Gesture.SHAKE, **{e.value: e for e in Expression}}


def body_tools(animator: Animator) -> Tools:
    tools = Tools()

    @tools.tool(
        ROBOT + "Show something with its head and antennas for a moment, without a word, to answer or to go with "
        "what you say: yes (a nod), no (shaking its head), joy (a laugh), excited, thoughtful, sigh (disappointed "
        "or tired), whisper (a secret), ahem (clearing its throat).",
        risk=Risk.WRITE,
        parameters={
            "type": "object",
            "properties": {"emotion": {"type": "string", "enum": list(EMOTIONS)}},
            "required": ["emotion"],
            "additionalProperties": False,
        },
    )
    async def emote(arguments: dict[str, Any]) -> str:
        await animator.show(EMOTIONS[arguments["emotion"]])
        return f"The robot showed {arguments['emotion']}."

    return tools
