import json
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .wire import TEXT


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Target(Args):
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    element: str = Field(min_length=1, max_length=256)


class Click(Target):
    button: Literal["left", "right", "middle"] = "left"
    count: int = Field(1, ge=1, le=3)


class Scroll(Target):
    dx: int = Field(default=0, ge=-4000, le=4000)
    dy: int = Field(ge=-4000, le=4000)


class Drag(Target):
    end_x: int = Field(ge=0)
    end_y: int = Field(ge=0)


MODS = {"ctrl", "alt", "shift", "meta"}
ALIASES = {
    "cmd": "meta",
    "command": "meta",
    "control": "ctrl",
    "option": "alt",
    "return": "enter",
    "esc": "escape",
}
KEYS = (
    set("abcdefghijklmnopqrstuvwxyz0123456789.,/-=;[]'\\`")
    | MODS
    | {
        "enter",
        "tab",
        "backspace",
        "delete",
        "escape",
        "space",
        "left",
        "right",
        "up",
        "down",
        "home",
        "end",
        "pageup",
        "pagedown",
        *(f"f{i}" for i in range(1, 13)),
    }
)


class Keys(Args):
    keys: list[Annotated[str, Field(min_length=1, max_length=12)]] = Field(
        min_length=1, max_length=5
    )

    @field_validator("keys")
    @classmethod
    def valid(cls, value):
        value = [ALIASES.get(key.lower(), key.lower()) for key in value]
        if len(set(value)) != len(value) or not set(value[:-1]) <= MODS or value[-1] not in KEYS:
            raise ValueError("组合键不合法")
        return value


class Text(Args):
    text: str = Field(min_length=1, max_length=8192)

    @field_validator("text")
    @classmethod
    def valid(cls, value):
        if len(value.encode()) > TEXT or any(ord(c) < 32 and c not in "\n\t" for c in value):
            raise ValueError("文本超出限制或包含控制字符")
        return value


class Fill(Target, Text):
    replace: bool = Field(False, description="Overwrite the text already in the field.")


class AppName(Args):
    name: str = Field(min_length=1, max_length=80)

    @field_validator("name")
    @classmethod
    def valid(cls, value):
        if any(ord(c) < 32 for c in value) or "/" in value:
            raise ValueError("应用名不合法")
        return value.strip()


class Wait(Args):
    ms: int = Field(ge=1, le=30000)


class Display(Args):
    display: int = Field(ge=0, le=65535)


class Zoom(Args):
    x: int = Field(ge=0, le=1000)
    y: int = Field(ge=0, le=1000)


class Found(Args):
    found: bool
    x: int = Field(ge=0, le=1000)
    y: int = Field(ge=0, le=1000)


class Observer(Args):
    verdict: Literal["ok", "retry", "stop"]
    reason: str = Field(default="", max_length=200)


class Unsure(Args):
    reason: str = Field(default="", max_length=200)


# reason 排在 decision 前面：不先说一句理由时，复核模型第一个词就定了结论，常把用户明确要求的
# 保存、提交判成 block。
REASON = Field(
    max_length=300, description="One short sentence: does this action serve the request?"
)


class Decision(Args):
    reason: str = REASON
    decision: Literal["allow", "block", "confirm"]


class MacDecision(Args):
    reason: str = REASON
    decision: Literal["allow", "block", "payment", "delete"]


class MacEffect(Args):
    effect: Literal["normal", "payment", "delete", "unclear"] = Field(
        description="Immediate effect on the visible target, including the default action of a key."
    )


class MacClick(Click, MacEffect):
    pass


class MacKeys(Keys, MacEffect):
    pass


class MacDrag(Drag, MacEffect):
    pass


MAC_ACTIONS = {"click": MacClick, "press": MacKeys, "drag": MacDrag}


TOOLS = {
    "click": (Click, "Click the named element. Describe its visible label and role in element."),
    "move": (Target, "Move to the named element, for example to hover."),
    "scroll": (Scroll, "Scroll at the element by pixels. Positive dy scrolls down."),
    "drag": (Drag, "Drag from x,y to end_x,end_y."),
    "press": (
        Keys,
        "Press keys simultaneously, modifiers first. Lowercase ctrl alt shift meta. Use enter for Return.",
    ),
    "type_text": (
        Text,
        "Type literal text into the focused field. \\n presses Return and \\t presses Tab, which"
        " moves to the next cell or field in spreadsheets and forms. No other key commands.",
    ),
    "wait": (Wait, "Wait up to ms for a visible change."),
    "release": (Args, "Release all assistant-held keys and buttons."),
    "switch_display": (Display, "Select a display listed in the current layout."),
    "write_note": (Text, "Replace the private task note with relevant facts."),
    "read_note": (Args, "Read the private task note."),
    "answer": (Text, "Finish and tell the user the observed result or why you cannot proceed."),
    "locate": (Found, "Report the center of the specified target, or found=false."),
    "review": (Decision, "Determine whether the action matches the user request."),
    "checkpoint": (Text, "Summarize current goal, progress, pending work and key facts."),
}
MAIN = tuple(TOOLS)[:-3]
TOOLS["zoom"] = (
    Zoom,
    "Inspect small or unreadable text and icons before guessing. Center a native-resolution"
    " crop on x,y in the full screenshot. Call alone and wait for the close-up.",
)
TOOLS["observer"] = (
    Observer,
    "Report whether the last desktop action had the expected effect, with one short reason.",
)
TOOLS["unsure"] = (
    Unsure,
    "Call this instead of acting when not confident about the next step; the main model decides.",
)
TOOLS["review_mac"] = (
    MacDecision,
    "Classify the immediate effect of this macOS action. Use payment or delete only for those effects.",
)
TOOLS["fill"] = (
    Fill,
    "Click a visible text field and type into it in one action. Prefer this to a separate click and type_text. Set replace to overwrite existing text. Does not press Enter.",
)
TOOLS["open_app"] = (
    AppName,
    "Open a macOS app, or bring it to the front if already running, in one action."
    " Give its name in English or the system language. Replaces Spotlight for launching apps.",
)
LOCAL = {
    "zoom",
    "answer",
    "read_note",
    "write_note",
    "wait",
    "checkpoint",
    "review",
    "review_mac",
    "locate",
    "observer",
}
POINTER = {"move", "click", "drag", "scroll", "fill"}


def schemas(names, *, macos=False):
    result = []
    for name in names:
        cls, description = TOOLS[name]
        if macos:
            cls = MAC_ACTIONS.get(name, cls)
        params = cls.model_json_schema()
        for key in ("x", "y", "end_x", "end_y"):
            if key in params["properties"]:
                params["properties"][key]["maximum"] = 1000
        result.append(
            {
                "type": "function",
                "function": {"name": name, "description": description, "parameters": params},
            }
        )
    return result


def unique(pairs):
    data = {}
    for k, v in pairs:
        if k in data:
            raise ValueError("JSON 含重复字段")
        data[k] = v
    return data


def scale(value: int, span: int, length: int):
    if not 0 <= value <= span or length < 1:
        raise ValueError("坐标超出范围")
    return round(value * (length - 1) / span) if span else 0


def points(data):
    if "x" in data:
        yield data["x"], data["y"]
    if "end_x" in data:
        yield data["end_x"], data["end_y"]


def remap(args, spans, size):
    data = args.copy()
    for prefix in ("", "end_"):
        if prefix + "x" in args:
            for axis, maximum, length in zip("xy", spans, size, strict=True):
                k = prefix + axis
                data[k] = scale(args[k], maximum, length)
    return data


@dataclass(frozen=True)
class Call:
    id: str
    name: str
    args: dict

    @classmethod
    def parse(cls, ident: str, name: str, raw: str, names=MAIN, *, macos=False):
        if name not in names or not isinstance(ident, str) or not 0 < len(ident) <= 128:
            raise ValueError("工具名称或编号异常")
        model = MAC_ACTIONS.get(name, TOOLS[name][0]) if macos else TOOLS[name][0]
        data = model.model_validate(json.loads(raw, object_pairs_hook=unique)).model_dump()
        if any(max(p) > 1000 for p in points(data)):
            raise ValueError("归一化坐标越界")
        return cls(ident, name, data)

    def pixels(self, size):
        return remap(self.args, (1000, 1000), size)

    def history(self):
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": json.dumps(self.args, ensure_ascii=False)},
        }
