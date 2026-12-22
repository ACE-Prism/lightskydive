"""浮窗的任务历史：指令、结束方式和回答，只存在本机。

文件和目录只有当前用户可读写。指令可能含私人信息，浮窗里可以一键清空。
"""

import json
import os
import time
from pathlib import Path

LIMIT = 50
# 结束原因在浮窗上的标记。没列出的都算没做完。
MARKS = {"running": "…", "answered": "✓", "stopped": "■"}


def default_path():
    state = os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state"
    return Path(state) / "lightskydive" / "tasks.json"


class Recent:
    def __init__(self, path=None, limit=LIMIT):
        self.path = Path(path) if path else default_path()
        self.limit = limit
        try:
            entries = json.loads(self.path.read_text(encoding="utf-8"))
            self.entries = [e for e in entries if isinstance(e, dict) and e.get("text")]
        except (OSError, ValueError):
            self.entries = []

    def add(self, text):
        self.entries.append(dict(at=time.time(), text=text, reason="running", answer=""))
        del self.entries[: -self.limit]
        self.save()

    def finish(self, reason, answer=""):
        """把还在进行中的条目记为结束。一项任务中途补充的指令一并结束。"""
        changed = False
        for entry in self.entries:
            if entry["reason"] == "running":
                entry.update(reason=reason, answer=answer)
                changed = True
        if changed:
            self.save()

    def clear(self):
        self.entries = []
        self.save()

    def latest(self, count):
        return list(reversed(self.entries[-count:]))

    def save(self):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(self.entries, out, ensure_ascii=False)
        os.replace(temporary, self.path)


def label(entry):
    """浮窗上的一行：结束标记、时间和指令。"""
    mark = MARKS.get(entry["reason"], "!")
    clock = time.strftime("%m-%d %H:%M", time.localtime(entry["at"]))
    return f"{mark}  {clock}  {' '.join(entry['text'].split())}"
