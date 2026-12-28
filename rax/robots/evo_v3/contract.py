"""Checked-in Evo tool definitions and input validation for offline and live consumers."""
import copy
import json
import math
from pathlib import Path

OPTIONAL_DYNAMICS = {"evo_dynamics", "evo_set_impedance"}
OPTIONAL_CAPABILITY_TOOLS = OPTIONAL_DYNAMICS | frozenset({"evo_probe_surface"})


def contract_tools():
    """Use optional schemas from the packaged Evo contract or its RAX mirror."""
    tools = json.loads(Path(__file__).with_name("tools.json").read_text())
    contract = Path(__file__).parent / "contract" / "tools.json"
    if contract.is_file():
        optional = [t for t in json.loads(contract.read_text()) if t["name"] in OPTIONAL_DYNAMICS]
        tools = [t for t in tools if t["name"] not in {x["name"] for x in optional}] + optional
    return tools


TOOLS = contract_tools()
ELEVATOR_TOOLS = json.loads(Path(__file__).with_name("elevator_tools.json").read_text())
CLIENT_TOOLS = TOOLS + ELEVATOR_TOOLS
CAMERAS = ("base", "left_arm", "right_arm")
BY_NAME = {tool["name"]: tool for tool in CLIENT_TOOLS}
CORE_TOOL_NAMES = frozenset(
    {
        "evo_capabilities",
        "evo_status",
        "evo_observe",
        "evo_history",
        "evo_hold",
        "evo_cancel",
    }
)
MOTION = frozenset(
    "evo_" + name
    for name in (
        "move_joints",
        "move_eef",
        "gripper",
        "move_carriage",
        "move_neck",
        "drive",
        "move_body",
        "follow_path",
        "move_pair",
        "set_grip",
        "normal_slide",
        "probe_surface",
    )
)
ACTION_KINDS = tuple(sorted(name.removeprefix("evo_") for name in MOTION))


def _compact_schema(node):
    if isinstance(node, dict):
        out = {}
        for key, val in node.items():
            if key == "required" and val == []:
                continue
            out[key] = _compact_schema(val)
        return out
    if isinstance(node, list):
        return [_compact_schema(item) for item in node]
    return node


def slim_tool_schema(tool, *, allowed_actions=None):
    """Return a compact wire copy of a checked-in tool schema.

    Full strict validation always uses `BY_NAME[name]["inputSchema"]`.
    """
    if tool["name"] == "evo_preview":
        kinds = [
            kind for kind in ACTION_KINDS
            if allowed_actions is None or kind in allowed_actions
        ]
        action_kind = {"type": "string", **({"enum": kinds} if kinds else {})}
        return {
            "name": "evo_preview",
            "description": (
                "Dry-run trajectory, limit, workspace and self-collision check. "
                "action takes {kind, ...matching evo_<kind> args}."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "include_trajectory": {"type": "boolean", "default": False},
                    "action": {
                        "type": "object",
                        "properties": {"kind": action_kind},
                        "required": ["kind"],
                        "additionalProperties": True,
                    },
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        }
    return {
        "name": tool["name"],
        "description": tool.get("description", tool["name"]),
        "inputSchema": _compact_schema(copy.deepcopy(tool["inputSchema"])),
    }


def validate_value(value, schema):
    """Validate the restricted, checked-in tool schema without a runtime dependency."""
    for keyword in ("oneOf", "anyOf"):
        if keyword not in schema:
            continue
        matches = 0
        for choice in schema[keyword]:
            try:
                validate_value(value, choice)
                matches += 1
            except ValueError:
                pass
        if keyword == "oneOf" and matches != 1:
            raise ValueError("arguments must match exactly one action schema")
        if keyword == "anyOf" and not matches:
            raise ValueError("arguments must match at least one alternative")
    if "const" in schema and value != schema["const"]:
        raise ValueError("invalid action kind")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError("value is not an allowed choice")
    kind = schema.get("type")
    if isinstance(value, dict) and set(schema.get("required", ())) - value.keys():
        raise ValueError("missing required arguments")
    if kind == "object":
        if not isinstance(value, dict):
            raise ValueError("expected an object")
        properties = schema.get("properties", {})
        extra = schema.get("additionalProperties", True)
        if extra is False and value.keys() - properties.keys():
            raise ValueError("unknown arguments")
        if (
            not schema.get("minProperties", 0)
            <= len(value)
            <= schema.get("maxProperties", 128)
        ):
            raise ValueError("invalid object size")
        for key, item in value.items():
            if not isinstance(key, str) or len(key) > 128:
                raise ValueError("invalid field name")
            validate_value(
                item, properties.get(key, extra if isinstance(extra, dict) else {})
            )
    elif kind == "array":
        if not isinstance(value, (list, tuple)) or not schema.get("minItems", 0) <= len(
            value
        ) <= schema.get("maxItems", 128):
            raise ValueError("invalid array size")
        for item in value:
            validate_value(item, schema["items"])
    elif kind in ("number", "integer"):
        if kind == "integer" and (
            not isinstance(value, int) or isinstance(value, bool)
        ):
            raise ValueError("expected an integer")
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError("expected a finite number")
        if "minimum" in schema and value < schema["minimum"]:
            raise ValueError("number is below minimum")
        if "maximum" in schema and value > schema["maximum"]:
            raise ValueError("number exceeds maximum")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            raise ValueError("number is below minimum")
    elif kind == "boolean":
        if not isinstance(value, bool):
            raise ValueError("expected a boolean")
    elif kind == "string":
        if not isinstance(value, str) or not schema.get("minLength", 1) <= len(
            value
        ) <= schema.get("maxLength", 1024):
            raise ValueError("expected a nonempty bounded string")
