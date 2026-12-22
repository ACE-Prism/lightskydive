import asyncio
import re
import time
from typing import Literal

from pydantic import Field

from .actions import LOCAL, TOOLS, Args, Text
from .wire import TEXT

TIMEOUT = 120
CHARS = 256
SERIAL_ID = re.compile(r"seq-([0-9]{1,100})-[0-9a-f]{16}")


class Header(Args):
    type: Literal["action"]
    id: str = Field(min_length=1, max_length=128)


class Cancel(Header):
    op: Literal["cancel"]


class Basis(Header):
    at: int = Field(gt=0)
    gen: int = Field(ge=0)


class Begin(Basis):
    op: Literal["begin"]
    name: str
    args: dict
    live: bool = False


class Delta(Basis):
    op: Literal["delta"]
    seq: int = Field(ge=0)
    text: str = Field(min_length=1, max_length=TEXT)


class Ready(Basis):
    op: Literal["ready"]
    decision: Literal["allow", "reviewed", "confirm", "block", "payment", "delete"]


class End(Ready):
    seq: int = Field(ge=0)
    tail: str = Field(default="", max_length=TEXT)


class Complete(Ready):
    name: str
    args: dict


def packets(ident, frame, name, args, decision, incremental):
    base = dict(id=ident, at=frame.at, gen=frame.gen)
    if incremental and name == "type_text" and len(args["text"]) > CHARS:
        yield dict(**base, op="begin", name=name, args={})
        value = args["text"]
        for seq, index in enumerate(range(0, len(value), CHARS)):
            yield dict(**base, op="delta", seq=seq, text=value[index : index + CHARS])
        yield dict(**base, op="ready", seq=seq + 1, decision=decision)
    else:
        yield dict(**base, op="ready", name=name, args=args, decision=decision)


class ActionIds:
    def __init__(self):
        self.latest = 0
        self.other = set()

    def __contains__(self, ident):
        if match := SERIAL_ID.fullmatch(ident):
            return int(match[1]) <= self.latest
        return ident in self.other

    def add(self, ident):
        # 无限步任务串行下发动作，只保留最大的已处理序号即可拒绝所有旧包。
        if match := SERIAL_ID.fullmatch(ident):
            self.latest = max(self.latest, int(match[1]))
        else:
            if len(self.other) >= 10000 and ident not in self.other:
                raise ValueError("无序动作编号过多")
            self.other.add(ident)


class ActionBuffer:
    def __init__(self):
        self.active = None
        self.retired = ActionIds()
        self.parts = []
        self.live = None

    def retire(self, ident):
        self.retired.add(ident)
        if self.active and self.active.id == ident:
            if self.live:
                self.live.cancel()
                self.live = None
            self.active = None
            self.parts.clear()

    def interrupt(self):
        if self.active:
            self.retire(self.active.id)

    def accept(self, event):
        op = event["op"]
        if op == "cancel":
            self.retire(Cancel.model_validate(event).id)
            return None
        ident = event["id"]
        if isinstance(ident, str) and ident in self.retired:
            return None
        if self.active and ident != self.active.id:
            # 网关一次只发一个动作。来了别的动作，说明手里这个没收尾的已经被它放弃了。
            self.interrupt()
        if op == "begin":
            begin = Begin.model_validate(event)
            if self.active or begin.name not in TOOLS or begin.name in LOCAL:
                raise ValueError("动作重复或不支持")
            if begin.live and begin.name != "type_text":
                raise ValueError("只有文字动作可以实时输入")
            if begin.name == "type_text":
                if begin.args:
                    raise ValueError("分片文字只能在 delta 中传入")
            else:
                TOOLS[begin.name][0].model_validate(begin.args)
            self.active = begin
            if begin.live:
                self.live = TextFeed()
            self.deadline = time.monotonic() + TIMEOUT
            self.size = 0
            return None
        if not self.active:
            ready = Complete.model_validate(event)
            self.retire(ready.id)
            return ready.model_dump()

        begin = self.active
        part = (Delta if op == "delta" else End).model_validate(event)
        if time.monotonic() >= self.deadline:
            self.interrupt()
            raise ValueError("动作已过期")
        if (part.id, part.at, part.gen) != (begin.id, begin.at, begin.gen) or part.seq != len(
            self.parts
        ):
            raise ValueError("动作编号、依据帧或分片顺序不匹配")
        if isinstance(part, Delta):
            self.size += len(part.text.encode())
            if begin.name != "type_text" or self.size > TEXT:
                raise ValueError("文字增量无效或超过 8 KiB")
            self.parts.append(part.text)
            if self.live:
                value = Text(text="".join(self.parts)).text
                self.live.put(value)
                if part.seq == 0:
                    return dict(
                        id=ident,
                        at=begin.at,
                        gen=begin.gen,
                        name=begin.name,
                        decision="allow",
                        args=dict(text=value),
                        feed=self.live,
                    )
            return None

        args = begin.args
        if part.tail and not self.live:
            raise ValueError("普通动作不接受实时输入的尾段")
        if begin.name == "type_text":
            args = Text(text="".join(self.parts) + part.tail).model_dump()
        if self.live:
            if part.decision not in {"allow", "reviewed"} or not self.parts:
                self.interrupt()
                raise ValueError("实时输入未获许可")
            self.live.finish(args["text"], part.decision)
            self.live = None
            self.retire(ident)
            return None
        self.retire(ident)
        return dict(part.model_dump(exclude={"seq"}), name=begin.name, args=args)


class TextFeed:
    def __init__(self):
        self.changed = asyncio.Event()
        self.value = ""
        self.done = False
        self.cancelled = False
        self.reviewed = False

    def put(self, value):
        self.value = value
        self.changed.set()

    def finish(self, value, decision):
        self.value = value
        self.reviewed = decision == "reviewed"
        self.done = True
        self.changed.set()

    def cancel(self):
        self.cancelled = True
        self.changed.set()

    async def read(self):
        # 同一次调度里抵达的多个片段可以合并检查，已输入的前缀不再下发。
        while True:
            await asyncio.wait_for(self.changed.wait(), TIMEOUT)
            self.changed.clear()
            if self.cancelled:
                raise asyncio.CancelledError
            value, done = self.value, self.done
            yield value
            if done:
                return
