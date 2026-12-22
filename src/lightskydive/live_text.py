import re

from pydantic import TypeAdapter, ValidationError

from .actions import Text
from .safety import SENSITIVE, classify

_TEXT = TypeAdapter(Text)
_OPEN = re.compile(r'\s*\{\s*"text"\s*:\s*"')
# 暂存可能横跨两个增量的敏感标记、命令首词和末尾组合字符。
_PENDING = re.compile(r"(?:[验密口私助银].?|[paoc].{0,11}|(?:^|[\s;&|])[a-z0-9]{1,7})\Z", re.I)


def prefix(raw):
    if not _OPEN.match(raw):
        return ""
    try:
        value = _TEXT.validate_json(raw, experimental_allow_partial="trailing-strings").text
    except ValidationError:
        return ""
    if match := _PENDING.search(value, max(0, len(value) - 12)):
        return value[: match.start()]
    return value[:-1]


class LiveText:
    def __init__(self, session):
        self.session = session
        self.ident = None
        self.sent = ""
        self.seq = 0
        self.partial = False

    async def update(self, call_id, raw, frame):
        s = self.session
        if not 0 < len(call_id) <= 128 or not s.gate.is_set():
            return
        value = prefix(raw)
        if not value or len(value) <= len(self.sent):
            return
        if classify("type_text", {"text": value}, frame.app, macos=True) != "allow":
            return
        if not self.ident:
            if SENSITIVE.search(s.intent) or s.dispatch.stale(frame, {}):
                return
            # 和旧动作仍有可能完全相同时，等完整参数交给重复检测。
            if any(
                a.call.name == "type_text" and a.call.args["text"].startswith(value)
                for a in (*s.loops.recent, s.loops.blocked)
                if a
            ):
                return
            self.frame = frame
            self.call_id = call_id
            self.ident, self.result = s.dispatch.begin()
            self.meta = dict(id=self.ident, at=frame.at, gen=frame.gen)
            s.acting = True
            await s.link.send(
                "action", **self.meta, op="begin", name="type_text", args={}, live=True
            )
            s.metrics.counts["live_text"] += 1
        if (
            self.result.done()
            or not value.startswith(self.sent)
            or s.dispatch.stale(self.frame, {}, typing=True)
        ):
            return
        await s.link.send(
            "action", **self.meta, op="delta", seq=self.seq, text=value[len(self.sent) :]
        )
        self.seq += 1
        self.sent = value

    async def finish(self, call):
        s = self.session
        if call.id != self.call_id or call.name != "type_text" or not self.sent:
            return "blocked: inconsistent text stream"
        value = call.args["text"]
        if not value.startswith(self.sent):
            return "blocked: inconsistent text prefix"
        if self.result.done():
            result = await s.dispatch.wait_ack(self.frame, self.result)
            # 客户端没等到收尾就回了执，它的缓冲里还留着这个动作的开头。不撤掉的话，下一个动作会被
            # 当成它的收尾，客户端解析失败退出。
            await s.link.send("action", op="cancel", id=self.ident)
            return await self.settle(result)
        s.dispatch.note = ""
        decision = await s.dispatch.review(call, self.frame, call.args)
        if decision not in {"allow", "reviewed"}:
            note = s.dispatch.note
            return "blocked: safety review" + (f". Reviewer: {note}" if note else "")
        if reason := s.dispatch.stale(self.frame, {}, typing=True):
            return reason
        await s.link.send(
            "action",
            **self.meta,
            op="ready",
            seq=self.seq,
            decision=decision,
            tail=value[len(self.sent) :],
        )
        result = await s.dispatch.wait_ack(self.frame, self.result)
        return await self.settle(result)

    async def settle(self, result):
        s = self.session
        s.dispatch.waiting.pop(self.ident, None)
        self.ident = None
        # 一个字都没打出去、只是执行前发现画面或焦点变了（skipped）时，按普通的跳过处理，模型看过
        # 新画面重发即可。被拦下（blocked，例如安全输入框）照旧暂停交给用户。旧客户端不报字数。
        self.partial = result != "ok" and not (
            result.startswith("skipped") and s.dispatch.last_ack.get("typed") == 0
        )
        self.sent = ""
        self.seq = 0
        return result

    async def cancel(self):
        if self.ident:
            s = self.session
            s.dispatch.waiting.pop(self.ident, None)
            self.partial = True
            self.ident, ident = None, self.ident
            await s.link.send("action", op="cancel", id=ident)
