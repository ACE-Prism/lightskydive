import json
import time
from collections import Counter
from dataclasses import dataclass, field

from .wire import timestamp


def failure_label(results):
    # 只发送固定分类，原始回执可能含任务笔记、页面数据或输入内容。
    for result in results:
        if result.startswith("ok"):
            continue
        for reason, label in (
            ("blocked: confirmation denied", "未获确认"),
            ("blocked: secure input", "安全输入"),
            ("blocked:", "安全拦截"),
            ("failed: capture or action timed out", "采集或执行超时"),
            ("failed:", "执行失败"),
            ("skipped: verify", "等待新画面"),
            ("skipped: target mismatch", "目标不一致"),
            ("skipped: target is disabled", "控件不可用"),
            ("skipped: target cannot be filled", "目标不可填写"),
            ("skipped: no text field", "没有输入焦点"),
            ("skipped: repeated", "操作重复"),
            ("skipped: menu bar clock", "已拦截通知中心误点"),
            ("skipped: focus", "焦点变化"),
            ("skipped: user", "用户接管"),
            ("skipped: app", "应用变化"),
            ("skipped: display", "显示器变化"),
            ("skipped: screen", "画面变化"),
        ):
            if result.startswith(reason):
                return label
        return "未执行"
    return None


@dataclass
class Metrics:
    counts: Counter = field(default_factory=Counter)
    client: dict = field(default_factory=dict)
    offset: float | None = None
    rtt: int | None = None
    latest: float = field(default_factory=time.monotonic)

    def pong(self, event):
        now = timestamp()
        self.rtt = now - event["origin"]
        self.offset = event["at"] - now + self.rtt / 2

    def record(self, event):
        keys = (
            "submit_accept_ms",
            "accept_ready_ms",
            "submit_ready_ms",
            "capture_ready_ms",
            "ready_start_ms",
            "execute_ms",
            "ack_ready_ms",
        )
        self.client[event["id"]] = {k: event[k] for k in keys if k in event}

    def collect(self, ids):
        return [self.client.pop(k) for k in ids if k in self.client]

    def elapsed(self):
        now = time.monotonic()
        delta = (now - self.latest) * 1000
        self.latest = now
        return round(delta, 2)


def timing_line(total):
    """当前任务的累计耗时，浮窗上显示成一行。

    网络是模型请求花在路上的时间，推理是等引擎出字的时间，执行是客户端从收到动作到做完。
    其他是总时间里剩下的部分：等画面稳定、抓屏、网关开销、暂停和用户接管。
    引擎前面有计时转发时，推理按服务端量出的计算时间算，不受链路快慢影响。
    边生成边执行时它和执行有重叠，几项相加可能超过总时间。
    """
    whole, net, infer, act = (total[k] / 1000 for k in ("ms", "net_ms", "infer_ms", "act_ms"))
    rest = max(0.0, whole - net - infer - act)
    return (
        f"累计 {whole:.1f} 秒 · 网络 {net:.1f} · 推理 {infer:.1f} · 执行 {act:.1f}"
        f" · 其他 {rest:.1f} · {total['steps']} 步"
    )


def write_stats(event, output):
    public = {"frame.stats", "session.ready", "session.end", "review", "telemetry", "input.paused"}
    if event["type"] in public:
        filtered = {
            k: v for k, v in event.items() if k not in {"text", "answer", "session", "message"}
        }
        print(json.dumps(filtered, ensure_ascii=False), file=output, flush=True)
