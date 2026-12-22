"""第二路视觉观察端。主路每一步开始时异步发起，结论只写入收件箱，由主步校验后再用。

旁路观察请求独立于主路的生成，只给「任务、上一步动作与回执、当前画面」，
不读主路历史、不提供工具。结论有年龄上限，过期作废。
"""

import asyncio
import base64
import io
import time
from collections import Counter
from contextlib import aclosing

from PIL import Image

from .engine import Stream
from .history import observation, text

UNSURE_HINT = (
    "\nIf you are not confident about what the next step should be, call unsure instead of"
    " guessing; the main model will take that step."
)

SYSTEM = (
    "You are a desktop action observer. You do not act. Given the task, the last action, its"
    " receipt and the current screenshot, judge whether the action had the expected effect."
    " Reply with exactly one tool call to observer: verdict ok if it worked, retry if it clearly"
    " did nothing or hit the wrong target, stop if it did harm or the task should not continue."
    " Keep reason to one short sentence."
)


def scaled_url(image, scale):
    width, height = image.size
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = image.resize(size, Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    small.save(buf, "WEBP", quality=80, method=1)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def signature(call):
    return call.name, str(call.args.get("element", ""))


def describe(call, result):
    args = {k: v for k, v in call.args.items() if k != "effect"}
    return f"{call.name}({args}) -> {result}"


class Duplex:
    def __init__(self, cfg, engine):
        self.cfg = cfg
        self.engine = engine
        self.counts = Counter()
        self.worker = None
        self.pending = None
        self.verdict = None
        self.noted = None
        self.failure = None

    def offer(self, session, frame, call, result, url, note="", task=""):
        """把上一步结果交给观察端。已有请求在跑时只保留最新一条。"""
        if self.failure:
            return
        item = (session, call, result, url, note, task)
        if self.worker is not None and not self.worker.done():
            self.pending = item
            self.counts["duplex_dropped"] += 1
            return
        self.pending = item
        self.worker = asyncio.create_task(self.consume())

    def build(self, call, result, url, note, task):
        body = f"Last action: {describe(call, result)}"
        if note:
            body += f"\nScreen change: {note}"
        head = f"Task: {task[:600]}\n{body}"
        return [
            text("system", SYSTEM),
            text("user", head),
            observation(url),
        ]

    async def consume(self):
        while self.pending is not None:
            item, self.pending = self.pending, None
            session, call, result, url, note, task = item
            started = time.monotonic()
            self.counts["duplex_requests"] += 1
            try:
                async with asyncio.timeout(self.cfg.duplex_seconds):
                    outcome = await self.engine.one(
                        session + "-duplex", self.build(call, result, url, note, task), "observer"
                    )
            except asyncio.CancelledError:
                raise
            except (TimeoutError, ConnectionError, RuntimeError, ValueError):
                self.counts["duplex_error"] += 1
                continue
            verdict = outcome["verdict"]
            reason = " ".join(str(outcome.get("reason", "")).split())[:160]
            self.verdict = (signature(call), verdict, reason, time.monotonic())
            self.counts[f"duplex_{verdict}"] += 1
            self.counts["duplex_ms_last"] = round(1000 * (time.monotonic() - started))

    def fresh(self):
        item = self.verdict
        if item is None:
            return None
        if time.monotonic() - item[3] > self.cfg.duplex_max_age:
            return None
        return item

    def intercept(self, call):
        """active 模式下，观察端判定上一步做错了时，拦下同样的动作重发。"""
        item = self.fresh()
        if item is None:
            return None
        sig, verdict, reason, _ = item
        if verdict != "stop":
            return None
        if sig != signature(call):
            return None
        if self.cfg.duplex_mode == "shadow":
            self.counts["duplex_would_intercept"] += 1
            return None
        self.counts["duplex_intercepted"] += 1
        return f"skipped: observer says {verdict}" + (f" ({reason})" if reason else "")

    async def take_note(self):
        """把上一轮观察结论写成一句话，附在下一步的观察前。ok 时不写。每条结论只用一次。"""
        if self.worker is not None and not self.worker.done() and self.cfg.duplex_wait:
            try:
                await asyncio.wait_for(asyncio.shield(self.worker), self.cfg.duplex_wait)
            except TimeoutError:
                pass
        item = self.fresh()
        if item is None or item is self.noted:
            return None
        self.noted = item
        _, verdict, reason, _ = item
        if verdict == "ok":
            return None
        if self.cfg.duplex_mode == "shadow":
            self.counts["duplex_would_note"] += 1
            return None
        self.counts["duplex_noted"] += 1
        detail = f": {reason}" if reason else ""
        if verdict == "retry":
            return (
                f"<observer>The previous action may not have worked{detail}."
                " Check the screen before repeating it.</observer>"
            )
        return (
            f"<observer>A check of the previous step doubts it{detail}."
            " Re-check the task requirements against the screen before continuing.</observer>"
        )

    def last(self):
        """最近一次观察结论，进每步统计，实验和复盘用。"""
        if self.verdict is None:
            return None
        _, verdict, reason, at = self.verdict
        return dict(verdict=verdict, reason=reason, age_ms=round(1000 * (time.monotonic() - at)))

    def draft_messages(self, history, frame, table, intent):
        """快车道请求：任务 + 进度笔记 + 最近的动作 + 当前画面（含控件表），不带历史截图。"""
        lines = [f"Task: {intent[:600]}"]
        if note := history.note.strip():
            lines.append("Progress note: " + note[:600])
        if history.checkpoint:
            lines.append("Saved progress: " + history.checkpoint[:600])
        recent = []
        for _, _, reply, outputs in history.turns[-16:]:
            for call, out in zip(reply["tool_calls"], outputs, strict=False):
                fn = call["function"]
                recent.append(f"- {fn['name']} {fn['arguments'][:120]} => {out['content'][:120]}")
        while recent and sum(len(line) for line in recent) > 2400:
            recent.pop(0)
        if recent:
            lines.append("Earlier actions:\n" + "\n".join(recent))
        for query in history.queries:
            if isinstance(query.get("content"), str):
                lines.append("Note: " + query["content"][:300])
        listing = table.text() if (table and self.cfg.duplex_draft_elements) else ""
        url = history.url(frame)
        if self.cfg.duplex_draft_scale < 1.0:
            url = scaled_url(frame.image, self.cfg.duplex_draft_scale)
        return [
            text("system", history.system),
            text("user", "\n".join(lines)),
            observation(url, listing),
        ]

    def draft_history(self, history, frame, table):
        """主路的消息结构原样拿来，旧截图换成文字占位，只留当前画面。"""
        messages = history.build(frame, table=table if self.cfg.duplex_draft_elements else None)
        keep = None
        for index, message in enumerate(messages):
            content = message.get("content")
            if isinstance(content, list) and any(
                isinstance(part, dict) and part.get("type") == "image_url" for part in content
            ):
                keep = index
        out = []
        for index, message in enumerate(messages):
            content = message.get("content")
            if isinstance(content, list):
                parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        if index == keep:
                            url = part["image_url"]["url"]
                            if self.cfg.duplex_draft_scale < 1.0:
                                url = scaled_url(frame.image, self.cfg.duplex_draft_scale)
                            parts.append({"type": "image_url", "image_url": {"url": url}})
                        else:
                            parts.append({"type": "text", "text": "[earlier screen]"})
                    else:
                        parts.append(part)
                message = dict(message, content=parts)
            out.append(message)
        if note := history.note.strip():
            out.insert(len(out) - 1, text("user", "Progress note: " + note[:600]))
        return out

    async def draft(self, session, frame, table, names):
        """观察引擎给当前画面直接出一个动作。超时或无效时返回 None，由主路照常处理。"""
        stream = Stream(names + ("unsure",), None, macos=session.macos)
        if self.cfg.duplex_draft_style == "history":
            messages = self.draft_history(session.history, frame, table)
        else:
            messages = self.draft_messages(session.history, frame, table, session.intent)
        if messages and messages[0].get("role") == "system":
            messages[0] = text("system", str(messages[0]["content"]) + UNSURE_HINT)
        calls = []
        started = time.monotonic()
        try:
            async with asyncio.timeout(self.cfg.duplex_wait):
                async with aclosing(
                    self.engine.generate(
                        session.id + "-draft", messages, self.cfg.duplex_draft_mode, stream
                    )
                ) as source:
                    async for call in source:
                        calls.append(call)
                        break
        except TimeoutError:
            self.counts["duplex_draft_timeout"] += 1
            return None
        except (asyncio.CancelledError, GeneratorExit):
            raise
        except Exception:
            self.counts["duplex_draft_error"] += 1
            return None
        if not calls:
            self.counts["duplex_draft_empty"] += 1
            return None
        if any(call.name == "unsure" for call in calls):
            self.counts["duplex_draft_unsure"] += 1
            return None
        self.counts["duplex_draft_ok"] += 1
        self.counts["duplex_draft_ms"] = round(1000 * (time.monotonic() - started))
        return calls, stream

    async def _pump(self, engine, session_id, messages, mode, stream, queue, explore=False):
        try:
            async with aclosing(
                engine.generate(session_id, messages, mode, stream, explore=explore)
            ) as source:
                async for call in source:
                    await queue.put((stream, "call", call))
            await queue.put((stream, "end", None))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await queue.put((stream, "error", exc))

    async def race(self, session, messages, mode, stream, names, explore=False):
        """同一份请求同时发给主路和观察引擎，谁先给出完整动作就用谁，另一条取消。"""
        other = Stream(names, None, macos=session.macos)
        queue = asyncio.Queue()
        pairs = ((session.engine, session.id, stream), (self.engine, session.id + "-race", other))
        pumps = [
            asyncio.create_task(self._pump(engine, sid, messages, mode, st, queue, explore=explore))
            for engine, sid, st in pairs
        ]
        winner = None
        failures = {}
        try:
            while winner is None:
                st, kind, payload = await queue.get()
                if kind == "call":
                    winner = st
                    break
                if kind == "error":
                    failures[st] = payload
                elif kind == "end":
                    failures[st] = ValueError("模型未给出有效动作")
                if len(failures) == 2:
                    raise failures.get(stream) or next(iter(failures.values()))
            self.counts["duplex_race_observer" if winner is other else "duplex_race_main"] += 1
            for task, (_, _, st) in zip(pumps, pairs, strict=True):
                if st is not winner and not task.done():
                    task.cancel()
            yield payload
            while True:
                st, kind, payload = await queue.get()
                if st is not winner:
                    continue
                if kind == "call":
                    yield payload
                elif kind == "error":
                    raise payload
                elif kind == "end":
                    break
        finally:
            for task in pumps:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*pumps, return_exceptions=True)
            if winner is other:
                stream.content = other.content
                stream.stats = other.stats

    async def cancel(self):
        self.pending = None
        if self.worker is not None:
            if not self.worker.done():
                self.worker.cancel()
            try:
                await self.worker
            except asyncio.CancelledError:
                pass
            self.worker = None
        self.verdict = None
