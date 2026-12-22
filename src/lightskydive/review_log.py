import asyncio
import json
import os
import re
import threading
import time
from datetime import datetime

from .safety import SENSITIVE
from .telemetry import failure_label

HIDDEN = "[已隐藏]"
QUOTED = re.compile(r"""“[^”]*”|「[^」]*」|‘[^’]*’|"[^"]*"|'[^']*'|【[^】]*】|`[^`]*`""")
PAYLOAD = re.compile(
    r"输入(?!框|栏|法)|键入|打字|粘贴|填入|填写|写入|写下|搜索(?!框|栏)|查找|发送|回复|发消息|内容为|"
    r"\b(?:type|enter|write|paste|fill|search|send|reply|insert)\b|[:：\n]",
    re.I,
)
PRIVATE = re.compile(
    r"https?://\S+|\S+@\S+|\d{6,}|(?:sk-|ghp_|Bearer\s+)\S+|"
    r"\b(?:token|secret|pin|credential)\b|令牌|凭证",
    re.I,
)
FILE = re.compile(r"review-\d{8}-\d{6}-[a-f0-9]{24}\.jsonl")


def clean(value, hidden=()):
    if SENSITIVE.search(value) or PRIVATE.search(value):
        return HIDDEN
    if any(item and item in value for item in hidden):
        return HIDDEN
    value = QUOTED.sub(HIDDEN, value)
    if match := PAYLOAD.search(value):
        value = value[: match.end()] + HIDDEN
    return value[:512]


def describe(call, result, hidden=()):
    args = call.args
    record = {"action": call.name}
    if "element" in args:
        record["target"] = clean(args["element"], hidden)
    for key in ("x", "y", "end_x", "end_y", "dx", "dy", "button", "count", "ms", "display"):
        if key in args:
            record[key] = args[key]
    if call.name == "press":
        record["keys"] = [
            key if len(key) > 1 or "meta" in args["keys"] else HIDDEN for key in args["keys"]
        ]
    if call.name in {"type_text", "fill"}:
        record["characters"] = len(args["text"])
    if call.name == "open_app":
        record["target"] = clean(args["name"], hidden)
    if result is None:
        record["status"] = "unconfirmed"
    else:
        # 回执可能含笔记或应用返回的原文，只记固定分类。
        record["status"] = result.partition(":")[0].split(" ")[0]
        if record["status"] not in {"ok", "skipped", "blocked", "failed"}:
            record["status"] = "unknown"
        if record["status"] != "ok":
            record["reason"] = failure_label([result])
    return record


def prune(directory, days):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (
        directory.is_symlink()
        or directory.stat().st_mode & 0o077
        or directory.stat().st_uid != os.getuid()
    ):
        raise PermissionError("浮窗复盘目录须由当前用户独占，权限为 0700")
    cutoff = time.time() - days * 86400
    for path in directory.glob("review-*.jsonl"):
        if FILE.fullmatch(path.name) and not path.is_symlink() and path.is_file():
            if path.stat().st_mtime < cutoff:
                path.unlink(missing_ok=True)


class ReviewLog:
    def __init__(self, cfg, session):
        self.directory = cfg.mac_review
        self.days = cfg.retention_days
        self.session = session
        self.file = None
        self.lock = threading.Lock()
        self.hidden = set()

    def write(self, kind, fields):
        with self.lock:
            self.append(kind, fields)

    def append(self, kind, fields):
        now = datetime.now().astimezone()
        if not self.file:
            prune(self.directory, self.days)
            name = f"review-{now:%Y%m%d-%H%M%S}-{self.session}.jsonl"
            fd = os.open(self.directory / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            self.file = os.fdopen(fd, "w", encoding="utf-8")
        entry = dict(time=now.isoformat(timespec="milliseconds"), event=kind, **fields)
        self.file.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.file.flush()

    async def log(self, event, /, **fields):
        # 事件名只按位置传，记录里可以有叫 kind 的字段，例如无效回复的错误类型。
        await asyncio.to_thread(self.write, event, fields)

    def close(self):
        with self.lock:
            if self.file:
                self.file.close()
            self.hidden.clear()

    def actions(self, calls, results):
        for call in calls:
            if call.name in {"type_text", "fill"}:
                self.hidden.add(call.args["text"])
        return [
            describe(call, results[i] if i < len(results) else None, self.hidden)
            for i, call in enumerate(calls)
        ]

    async def interrupted(self, frame, calls, results, typing):
        await self.log(
            "interrupted",
            app=clean(frame.app),
            frame_at=frame.at,
            typing=typing,
            actions=self.actions(calls, results),
        )

    async def step(self, frame, calls, results, stats, detail):
        await self.log(
            "step",
            step=stats["index"],
            app=clean(frame.app),
            frame_at=frame.at,
            screen=frame.image.size,
            view="detail" if detail else "screen",
            actions=self.actions(calls, results),
            first_ms=round(stats["gateway_ttft_ms"]) if stats["gateway_ttft_ms"] else None,
            prepare_ms=round(stats["prepare_ms"]),
            step_ms=round(stats["step_ms"]),
            client=[
                {k: v for k, v in timing.items() if type(v) in (int, float)}
                for timing in stats["client"]
            ],
            counts=stats["counts"],
        )
