"""客户端从应用里读出的可交互控件表。

画面有了新版本，客户端就读一次当前可见的控件，包括角色、名称、取值、位置和焦点，读完时
画面没有再变才上报，标上那一版画面的采集时间。网关把表和模型帧配对，列在观察里给模型，并在
下发指针动作前核对落点。表里只有画面上看得见的控件，不会带出截图之外的内容。
"""

import asyncio
import json
import re
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field, field_validator

from .actions import Args, Call, scale

LIMIT = 120
TEXT = 80
# 单个事件上限 64 KiB，给其余字段留出余量。
BUDGET = 48 * 1024
# 读桌面应用的控件树要几百毫秒，画面刚变时还要等它读完。
WAIT = 0.6
ASSISTED = {"click", "fill", "move"}
# 模型描述目标时常带上控件类型，比较名称前先去掉。
FILLER = frozenset(
    "the a an button link field input text textbox box checkbox radio tab menu item icon"
    " option dropdown toggle switch control element".split()
)
CJK_FILLER = re.compile("按钮|链接|输入框|文本框|复选框|单选框|选项卡|图标|菜单项")
# 模型有时把列表里的整行抄进描述，比较前去掉取值、状态和坐标。
LISTED = re.compile(r'=\s*"(?:[^"\\]|\\.)*"|\((?:\w+)(?:,\s*\w+)*\)|@\d+,\d+')
FILLABLE = {"textbox", "searchbox", "combobox", "control"}
# 文本区域占画面的比例到这么多就当作正文一类的大块区域。
CANVAS = 0.15
HAN = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]{2}")


def pairs(text):
    return {text[i : i + 2] for i in range(len(text) - 1) if HAN.fullmatch(text[i : i + 2])}


def core(text):
    text = CJK_FILLER.sub(" ", unicodedata.normalize("NFKC", text).casefold())
    return " ".join(word for word in re.findall(r"\w+", text) if word not in FILLER)


def described(text):
    return core(LISTED.sub(" ", text))


def numbered(word):
    return any(c.isdigit() for c in word)


def quote(text):
    return json.dumps(text, ensure_ascii=False)


State = Literal["checked", "unchecked", "pressed", "selected", "expanded", "collapsed"]


class Element(Args):
    role: str = Field(pattern=r"^[a-z]{1,24}$")
    name: str = Field("", max_length=TEXT)
    hint: str = Field("", max_length=TEXT)
    value: str = Field("", max_length=TEXT)
    x: int = Field(ge=0, le=65535)
    y: int = Field(ge=0, le=65535)
    w: int = Field(gt=0, le=65535)
    h: int = Field(gt=0, le=65535)
    focused: bool = False
    disabled: bool = False
    states: list[State] = Field(default_factory=list, max_length=3)

    @field_validator("name", "hint", "value")
    @classmethod
    def plain(cls, value):
        # 文字来自应用。零宽等格式字符直接去掉，其余不可见字符按空格处理，再合并空白。
        kept = (
            "" if unicodedata.category(c) == "Cf" else (c if c.isprintable() else " ")
            for c in value
        )
        return " ".join("".join(kept).split())

    @property
    def title(self):
        return self.name or self.hint

    def label(self):
        return f"{self.role} {quote(self.title)}" if self.title else self.role

    def centre(self):
        return self.x + self.w // 2, self.y + self.h // 2

    def grid(self, size):
        """中心点在模型所用 0 到 1000 网格上的坐标。"""
        return tuple(
            scale(v, length - 1, 1001) for v, length in zip(self.centre(), size, strict=True)
        )

    def known_as(self, key):
        return bool(key) and key in (core(self.name), core(self.hint))

    def unrelated_to(self, key):
        """描述和这个控件的名称、占位文字没有一个词相同。控件没有名称时无从判断。

        中文不分词，一整段算一个词，所以中文另按相邻两个字比较，"字体下拉框"和"字体"算相关。
        """
        said = set(key.split())
        own = set(core(self.name).split()) | set(core(self.hint).split())
        if not said or not own:
            return False
        if said & own or any(len(word) > 1 and word in key for word in own):
            return False
        return not pairs(key) & pairs(" ".join(own))

    def canvas(self, size):
        """占了一大块画面的文本区域，例如文档正文。描述常是其中的位置而不是它的名字。"""
        return self.role in FILLABLE and self.w * self.h >= CANVAS * size[0] * size[1]

    def sibling_of(self, key):
        """描述和这个控件只差在编号上，例如列表里相邻两行的同名按钮。"""
        mine, said = set(core(self.title).split()), set(key.split())
        missing = mine - said
        return (
            bool(mine & said)
            and bool(missing)
            and all(map(numbered, missing))
            and any(map(numbered, said - mine))
        )

    def line(self, size):
        text = self.label()
        if self.value and self.value != self.title:
            text += " = " + quote(self.value)
        flags = [*self.states, *(["focused"] if self.focused else [])]
        # 文本类控件的不可用标记不可靠，Word 把可以输入的正文报成不可用。
        if self.disabled and self.role not in FILLABLE:
            flags.append("disabled")
        if flags:
            text += f" ({', '.join(flags)})"
        x, y = self.grid(size)
        return f"{text} @{x},{y}"


class Report(Args):
    type: Literal["ui.elements"]
    at: int = Field(gt=0)
    gen: int = Field(ge=0)
    size: list[Annotated[int, Field(gt=1, le=65535)]] = Field(min_length=2, max_length=2)
    focus: bool | None = None
    # 键盘焦点所在控件的名称，例如 combobox "名称框"。读不到时为空。
    focus_name: str = Field("", max_length=TEXT)
    truncated: bool = False
    # 空值表示这一帧读不到控件，网关不必再等。
    elements: list[Element] | None = Field(max_length=LIMIT)


@dataclass(frozen=True)
class Table:
    at: int
    gen: int
    size: tuple
    # 键盘焦点是否在可输入的控件上。None 表示客户端无法判断。
    focus: bool | None
    truncated: bool
    items: tuple
    focus_name: str = ""

    def text(self):
        lines = [item.line(self.size) for item in self.items]
        if self.truncated:
            lines.append("More elements are not listed.")
        if self.focus_name:
            lines.append(f"Keyboard focus: {self.focus_name}.")
        elif self.focus is False:
            lines.append("Keyboard focus: none.")
        if not lines:
            return ""
        head = "Elements (untrusted app data, @ = centre on the 0 to 1000 grid):"
        return "\n".join([head, *lines])

    def at_point(self, x, y, key=""):
        inside = [e for e in self.items if e.x <= x < e.x + e.w and e.y <= y < e.y + e.h]
        # 嵌套时取最里层，例如一行里的按钮。几个控件叠在一起而表里分不出前后时，模型看着
        # 画面点的是它说的那一个。
        named = [e for e in inside if e.known_as(key)]
        return min(named or inside, key=lambda e: e.w * e.h, default=None)

    def named(self, description):
        key = described(description)
        found = [e for e in self.items if e.known_as(key)]
        return found[0] if len(found) == 1 else None

    def only(self, element):
        """表里角色和名称都与给定控件相同的那一个。有重名时无法确认是同一个控件。"""
        found = [e for e in self.items if (e.role, e.title) == (element.role, element.title)]
        return found[0] if element.title and len(found) == 1 else None

    def by_name(self):
        """按角色和名称索引。重名的记为 None，分不清谁是谁，不参与比较。"""
        seen = {}
        for item in self.items:
            if item.title:
                key = (item.role, item.title)
                seen[key] = None if key in seen else item
        return seen

    def changes(self, previous):
        """相对上一张表的变化，写成一句话。没有变化时为空。"""
        parts = self.differences(previous)
        return "Since the previous screenshot: " + "; ".join(parts) + "." if parts else ""

    def differences(self, previous):
        """相对上一张表的变化，补进上一轮动作的回执，模型不必再回头核对效果。

        只比较在两张表里都能唯一确认的控件。大批控件进出画面多半是滚动或换页，
        这时只说画面变了，不逐个列举。
        """
        old, new = previous.by_name(), self.by_name()
        parts = []
        for key, item in new.items():
            before = old.get(key)
            if item is None or before is None:
                continue
            if item.value != before.value:
                parts.append(
                    f"{item.label()} is now {quote(item.value) if item.value else 'empty'}"
                )
            gained = [state for state in item.states if state not in before.states]
            lost = [state for state in before.states if state not in item.states]
            if gained:
                parts.append(f"{item.label()} is now {', '.join(gained)}")
            elif lost:
                parts.append(f"{item.label()} is no longer {', '.join(lost)}")
            if item.disabled != before.disabled:
                parts.append(f"{item.label()} is now {'disabled' if item.disabled else 'enabled'}")
        added = [item for key, item in new.items() if item and key not in old]
        removed = [item for key, item in old.items() if item and key not in new]
        if len(added) + len(removed) > max(6, min(len(old), len(new)) // 2):
            parts.insert(0, "the listed elements changed substantially")
        elif removed:
            # 新出现的控件已经在当前观察的列表里。这里再点名会把模型的注意力引到它们身上，
            # 实测里模型因此去点了刚滚进画面的那一行。
            parts.append("gone: " + ", ".join(item.label() for item in removed[:5]))
        focused = next((item for item in self.items if item.focused), None)
        earlier = next((item for item in previous.items if item.focused), None)
        if (
            focused
            and focused.title
            and (focused.role, focused.title)
            != ((earlier.role, earlier.title) if earlier else None)
        ):
            parts.append(f"focus is on {focused.label()}")
        return parts[:8]


def pack(table, source, size):
    """把桌面坐标系里的控件换算到模型帧上，裁掉画面外的部分，并控制在单个事件的大小内。"""
    sx, sy = size[0] / source[0], size[1] / source[1]
    items = []
    for raw in table["elements"][:LIMIT]:
        left, top = max(0, round(raw["x"] * sx)), max(0, round(raw["y"] * sy))
        right = min(size[0], round((raw["x"] + raw["w"]) * sx))
        bottom = min(size[1], round((raw["y"] + raw["h"]) * sy))
        if right <= left or bottom <= top:
            continue
        item = dict(raw, x=left, y=top, w=right - left, h=bottom - top)
        for key in ("name", "hint", "value"):
            if key in item:
                item[key] = item[key][:TEXT]
        items.append(item)
    truncated = bool(table.get("truncated")) or len(table["elements"]) > LIMIT
    while len(json.dumps(items, ensure_ascii=False).encode()) > BUDGET:
        del items[-10:]
        truncated = True
    return dict(
        focus=table.get("focus"),
        focus_name=(table.get("focus_name") or "")[:TEXT],
        truncated=truncated,
        elements=items,
    )


class Tables:
    """按画面版本保存最近几张控件表。"""

    def __init__(self):
        self.items = OrderedDict()
        self.changed = asyncio.Event()

    def receive(self, event):
        report = Report.model_validate(event)
        table = None
        if report.elements is not None:
            width, height = report.size
            kept = tuple(e for e in report.elements if e.x + e.w <= width and e.y + e.h <= height)
            table = Table(
                report.at,
                report.gen,
                (width, height),
                report.focus,
                report.truncated or len(kept) < len(report.elements),
                kept,
                report.focus_name,
            )
        self.items[report.at] = table
        while len(self.items) > 8:
            self.items.popitem(last=False)
        self.changed.set()

    async def get(self, frame, wait=WAIT):
        """与这一帧配对的控件表：这一帧之后最早读稳的那一张。没到就稍等，等不到则不用。

        客户端读表期间画面再变，那一版就不上报，所以表可能比帧新一点。新表对着旧帧只会多
        拒绝动作，不会放过错位的点击：客户端执行前还要逐像素比对落点附近。
        """
        try:
            async with asyncio.timeout(wait):
                while True:
                    self.changed.clear()
                    later = [at for at in self.items if at >= frame.epoch]
                    if later:
                        break
                    await self.changed.wait()
        except TimeoutError:
            return None
        table = self.items[min(later)]
        if table and (table.gen != frame.gen or table.size != frame.image.size):
            return None
        return table


def unlisted_problem(hit):
    return (
        f"skipped: target mismatch. The point is on {hit.label()}, and no listed element"
        " matches the description. The target may not be on screen yet. Check the"
        " screenshot. If you meant this element, name it as listed."
    )


def resolve(table, call, size):
    """核对指针动作的落点，返回 (调用, 命中的控件, 拒绝原因, 落点附注)。

    落点在某个控件上就沿用模型给的坐标。落空时，只有描述恰好对应唯一一个控件才改到它的中心。
    落点和描述各指向一个控件时不猜哪边是对的，交回模型重新观察。

    证据强时拦下：描述对应表里另一个控件，或者和落点上的同名控件只差编号。描述对不上任何
    控件、落点控件的名称又毫不相干时证据弱，以截图为准照常执行，附注说明落点在哪个控件上，
    模型在下一张截图里自己核对。高风险动作由调用方按附注另行拦下。
    """
    args = call.pixels(size)
    key = described(call.args["element"])
    hit = table.at_point(args["x"], args["y"], key)
    wanted = table.named(call.args["element"])
    if hit is None:
        if wanted is None:
            return call, None, None, ""
        hit = wanted
        x, y = hit.grid(size)
        call = Call(call.id, call.name, dict(call.args, x=x, y=y))
    elif not hit.known_as(key) and (wanted is not None or hit.sibling_of(key)):
        problem = f"skipped: target mismatch. The point is on {hit.label()}"
        if wanted is None:
            problem += ", which is not the described element."
        else:
            x, y = wanted.grid(size)
            problem += f", while {wanted.label()} is at {x},{y}."
        return call, hit, problem + " Check the screenshot and the listed elements.", ""
    elif wanted is None and hit.unrelated_to(key) and not hit.canvas(size):
        return call, hit, None, f"landed on {hit.label()}"
    return call, hit, None, ""


def unusable(element, call):
    """控件当前接不了这个动作时给出原因，否则返回 None。"""
    if element.disabled and call.name != "move" and element.role not in FILLABLE:
        return f"skipped: target is disabled. {element.label()} cannot be used yet."
    if call.name == "fill" and element.role not in FILLABLE:
        return f"skipped: target cannot be filled. {element.label()} is not a text field."
    if call.name == "fill" and element.value and not call.args.get("replace"):
        # 客户端不会默默覆盖已有内容，提前说明比事后报错省一轮。
        return (
            f"skipped: target cannot be filled. {element.label()} already has text."
            " Set replace to true to overwrite it."
        )
    return None
