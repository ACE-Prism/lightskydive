import asyncio
import logging
import secrets
import time
from contextlib import aclosing

import aiohttp

from .actions import LOCAL, POINTER, Call
from .detail import DetailRequest
from .dispatch import Dispatcher, moving
from .elements import ASSISTED, Tables, resolve, unlisted_problem, unusable
from .engine import InvalidTool, ModelTimeout, Stream
from .frames import AFTER, MIN_CHANGE, Observer, changes, matches
from .guard import QUIET
from .history import History, text
from .live_text import LiveText
from .loops import LoopGuard
from .review_log import ReviewLog, clean
from .safety import classify, unrelated_clock
from .telemetry import Metrics, failure_label
from .wire import timestamp

# 动作下发前画面或焦点变了，客户端没有执行。这不是模型选错了，同一个动作连续遇到这么多次
# 才交回给用户。其它失败仍然是第二次就交回。
STALE = ("skipped: screen changed", "skipped: focus may have changed")
STALE_LIMIT = 4
# 这些动作执行后，回执里说明键盘焦点落在了哪个控件上。
FOCUSED = {"click", "drag", "press", "type_text", "fill", "open_app"}
# 动作之后画面没变时最多等这么久再取帧，期间变了就用变了的那一张。
WAIT = 0.3


async def _echo(items):
    for item in items:
        yield item


class Session:
    def __init__(self, cfg, link, engine, reviewer=None, observer_engine=None):
        self.cfg = cfg
        self.link = link
        self.engine = engine
        self.reviewer = reviewer
        self.duplex = None
        if cfg.duplex_mode != "off" and observer_engine is not None:
            from .duplex import Duplex

            self.duplex = Duplex(cfg, observer_engine)
        self.last_action = None
        self._duplex_seen = {}
        self.id = secrets.token_hex(12)
        self.observer = Observer(dynamic=cfg.dynamic_tiles)
        self.metrics = Metrics()
        self.dispatch = Dispatcher(self)
        self.layout = []
        self.gen = 0
        self.version = 0
        self.intent = ""
        # 语音边说边做：草稿指令替换上一份草稿（intent/history 里的文本），句末 final 转正。
        self.voice_draft = None
        self.voice_base = ""
        self.voice_query = None
        self.voice_initial = None
        self.voice_answer = None
        # 当前一句已答完（task.end 之后、还没来新指令）：这段空闲期里的手动操作、取消暂停都不该再跑。
        self.awaiting = False
        self.history = None
        self.task = None
        self.gate = asyncio.Event()
        self.gate.set()
        self.quiet = 0.0
        self.after = 0
        self.steps = 0
        self.hard = True
        # 动作之后画面连续没有变化的步数，见 adaptive_stall。
        self.stalled = 0
        # 卡住的迹象，只给 adaptive_trigger = "trouble" 用：上一步失败、回复无效或画面一直没变。
        self.trouble = False
        self.last_major = 0
        self.ended = False
        self.warm = None
        self.warm_duplex = None
        self.error = None
        self.acting = False
        self.incremental = False
        self.live_text = False
        self.partial_text = False
        self.fill = False
        self.open_app = False
        self.frame_ack = False
        self.frame_delta = False
        self.provisional = None
        self.early = False
        self.picked = {}
        self.home = None
        self.macos = False
        self.mac_fixture = False
        self.paused = False
        self.invalid_tools = 0
        self.interruptions = 0
        self.last_failure = None
        self.failures = 0
        self.loops = LoopGuard()
        self.settle_next = False
        self.clock_blocked = False
        self.spotlight = False
        self.answer_rechecked = False
        self.can_zoom = False
        self.detail_request = DetailRequest()
        self.detail = None
        self.review_log = None
        self.tables = Tables()
        self.use_elements = False
        # 这一帧的控件表说键盘焦点在能打字的输入区里（例如文档正文）。
        self.editing = False
        self.restarting = False
        self.targets = {}
        # 当前任务的累计耗时，从最近一次提交指令算起。
        self.task_started = time.monotonic()
        self.task_base = (0.0, 0.0)
        self.task_act = 0.0
        self.task_steps = 0

    def spent(self):
        """本会话的模型请求累计花在路上和等引擎的秒数，含复核、定位和被取消的请求。"""
        net = infer = 0.0
        for engine in {id(e): e for e in (self.engine, self.reviewer) if e}.values():
            for suffix in ("", "-review", "-locate"):
                row = engine.spent.get(self.id + suffix)
                if row:
                    net, infer = net + row[0], infer + row[1]
        return net, infer

    def totals(self, client):
        """当前任务到这一步为止的累计：总时间、模型请求在路上和在引擎里的时间、客户端执行。

        执行从动作送达客户端算到做完，包含执行前的抓屏核对和等用户确认。总时间里其余的部分
        是等画面稳定、抓屏、网关自己的开销，以及暂停和用户接管。
        """
        self.task_act += sum(c.get("ready_start_ms", 0) + c.get("execute_ms", 0) for c in client)
        self.task_steps += 1
        net, infer = self.spent()
        return dict(
            ms=round(1000 * (time.monotonic() - self.task_started)),
            net_ms=round(1000 * (net - self.task_base[0])),
            infer_ms=round(1000 * (infer - self.task_base[1])),
            act_ms=round(self.task_act),
            steps=self.task_steps,
        )

    async def stop_job(self):
        if self.task and not self.task.done():
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        await self.stop_warm()
        if self.duplex is not None:
            await self.duplex.cancel()
        await self.engine.discard(self.id)
        self.detail = None

    async def stop_warm(self):
        for job in (self.warm, self.warm_duplex):
            if job:
                if not job.done():
                    job.cancel()
                    self.metrics.counts["prefill_cancelled"] += 1
                try:
                    await job
                except asyncio.CancelledError:
                    pass
        self.warm = None
        self.warm_duplex = None

    async def close(self):
        try:
            await self.stop_job()
        finally:
            await self.engine.close(self.id)
            if self.review_log:
                try:
                    if not self.ended:
                        await self.review_log.log("end", reason="disconnected", steps=self.steps)
                finally:
                    await asyncio.to_thread(self.review_log.close)
            if self.history:
                self.history.close(self.id)

    async def end(self, reason, answer=""):
        if not self.ended:
            self.ended = True
            if self.review_log:
                await self.review_log.log("end", reason=reason, steps=self.steps)
            await self.link.send(
                "session.end",
                reason=reason,
                answer=answer,
                steps=self.steps,
                counts=dict(self.metrics.counts),
            )

    async def answer_turn(self, answer):
        """一轮任务答完。语音输入模式不断开会话：发 task.end 后继续听下一句，接着做。"""
        # 已有回答、等着下一句：用户这时点按钮、动鼠标（user.preempt）或取消暂停都不该再跑一轮。
        self.awaiting = True
        if self.cfg.live_voice in ("google", "openai"):
            await self.link.send(
                "task.end",
                reason="answered",
                answer=answer,
                steps=self.steps,
                counts=dict(self.metrics.counts),
            )
            return
        await self.end("answered", answer)

    async def event(self, event):
        kind = event["type"]
        if kind == "hello":
            if self.layout or event["protocol"] != 1:
                raise ValueError("重复建连或协议不兼容")
            if (
                self.cfg.backend == "api"
                and not self.cfg.api_desktop
                and "isolated" not in event.get("capabilities", ())
            ):
                # 截图会离开本机，默认只为自带隔离环境的客户端服务。
                await self.end(
                    "refused",
                    "托管 API 只接收隔离环境的画面。真实桌面请改用本机模型，或在配置中设置 api_desktop。",
                )
                return
            self.layout = event["layout"]
            self.incremental = "action.delta" in event.get("capabilities", ())
            self.frame_ack = "frame.ack" in event.get("capabilities", ())
            self.frame_delta = self.cfg.frame_delta and "frame.delta" in event.get(
                "capabilities", ()
            )
            self.macos = "macos" in event.get("capabilities", ())
            self.live_text = (
                self.macos
                and self.incremental
                and self.cfg.live_text
                and not self.cfg.baseline
                and "text.live" in event["capabilities"]
            )
            self.can_zoom = self.macos and self.cfg.zoom and "frame.detail" in event["capabilities"]
            self.mac_fixture = "macos.fixture" in event.get("capabilities", ())
            home = event.get("home")
            if home is not None and not (
                isinstance(home, str)
                and home.startswith("/")
                and 1 < len(home) <= 256
                and all(ord(c) >= 32 for c in home)
            ):
                raise ValueError("家目录无效")
            self.home = home if self.macos else None
            self.open_app = (
                self.macos
                and self.cfg.open_app
                and not self.cfg.baseline
                and "app.open" in event.get("capabilities", ())
            )
            self.fill = (
                self.cfg.multi and not self.cfg.baseline and "fill" in event.get("capabilities", ())
            )
            self.use_elements = (
                self.cfg.elements
                and not self.cfg.baseline
                and "elements" in event.get("capabilities", ())
            )
            await self.link.send(
                "session.ready",
                session=self.id,
                version=1,
                voice=bool(
                    self.cfg.speech or self.cfg.voice_endpoint or self.cfg.live_voice != "off"
                ),
                elements=self.use_elements,
                dynamic=self.cfg.dynamic_tiles,
                frame_ack=self.frame_ack,
                frame_delta=self.frame_delta,
            )
            await self.link.send("ping", origin=timestamp())
            self.engine.keep_warm()
        elif not self.layout:
            raise ValueError("请先发送 hello")
        elif kind == "pong":
            self.metrics.pong(event)
        elif kind == "input.pause":
            if type(event["active"]) is not bool or event["version"] <= self.version:
                raise ValueError("暂停请求无效")
            self.version = event["version"]
            self.paused = event["active"]
            await self.stop_job()
            if self.review_log:
                await self.review_log.log("pause" if self.paused else "resume", reason="user")
            self.hard = True
            self.after = max(self.after, event["at"])
            await self.link.send("input.paused", active=self.paused, version=self.version)
            if self.paused:
                self.metrics.counts["pauses"] += 1
            elif self.history and not self.awaiting:
                # 客户端在继续时按接管处理，静默期内到达的动作一律拒绝。网关等它过去再取帧，
                # 否则模型的第一个动作会白白被跳过。
                duration = QUIET["pointer"]
                self.quiet = max(self.quiet, time.monotonic() + duration)
                self.after = max(self.after, event["at"] + round(duration * 1000))
                self.partial_text = False
                self.loops = LoopGuard()
                self.last_failure = None
                self.failures = 0
                self.clock_blocked = False
                self.spotlight = False
                self.history.queries.append(
                    text(
                        "user",
                        "Control returned. I may have changed the screen. Check the new screenshot before continuing.",
                    )
                )
                self.gate.set()
                self.task = asyncio.create_task(self.run())
        elif kind == "input.compose":
            if event["active"]:
                self.gate.clear()
            else:
                self.gate.set()
        elif kind == "input.text":
            if not event["final"]:
                await self.link.send("status", message=event["text"], partial=True)
                return
            task = event["text"].strip()
            if not task:
                raise ValueError("指令不能为空")
            draft = bool(event.get("draft"))
            if draft and task == self.voice_draft:
                return
            if (
                not draft
                and self.voice_draft is not None
                and "".join(task.split()) == "".join(self.voice_draft.split())
            ):
                # 句末整句和已应用的草稿只差空格：不用再停一次重跑，把草稿换成正式文本即可。
                self.intent = (self.voice_base + "\n" + task).strip()
                if self.history is not None:
                    if self.voice_initial is not None and self.history.initial.startswith(
                        self.voice_initial
                    ):
                        self.history.initial = (
                            task + self.history.initial[len(self.voice_initial) :]
                        )
                    elif self.voice_query is not None and self.voice_query in self.history.queries:
                        self.voice_query["content"] = task
                self.voice_draft = None
                self.voice_query = None
                self.voice_initial = None
                answer = self.voice_answer
                self.voice_answer = None
                if answer is not None:
                    await self.answer_turn(answer)
                return
            await self.stop_job()
            self.awaiting = False
            self.voice_answer = None
            self.engine.keep_warm()
            self.paused = False
            self.partial_text = False
            self.gate.set()
            self.after = max(self.after, event["at"])
            if draft:
                if self.voice_draft is None:
                    self.voice_base = self.intent
                self.intent = (self.voice_base + "\n" + task).strip()
                self.voice_draft = task
            elif self.voice_draft is not None:
                self.intent = (self.voice_base + "\n" + task).strip()
                self.voice_draft = None
            else:
                self.intent = (self.intent + "\n" + task).strip()
            if self.macos and self.cfg.mac_review:
                if not self.review_log:
                    self.review_log = ReviewLog(self.cfg, self.id)
                await self.review_log.log(
                    "amend" if self.history else "task",
                    instruction=clean(task, self.review_log.hidden),
                )
            self.invalid_tools = 0
            self.last_failure = None
            self.failures = 0
            self.loops = LoopGuard()
            self.clock_blocked = False
            self.spotlight = False
            self.answer_rechecked = False
            if not self.history:
                self.history = History(self.cfg, task, self.layout)
                if self.can_zoom:
                    self.history.names += ("zoom",)
                    self.history.system += (
                        " Use zoom alone on tiny, blurry or hard-to-distinguish labels and icons"
                        " before guessing, clicking or transcribing. Skip zoom when clear."
                        " A zoom shows a fresh close-up for one turn. No input is sent."
                    )
                if self.macos or self.mac_fixture:
                    self.history.system += (
                        " The operating system is macOS. Use macOS conventions."
                        " In press, meta means Command, alt means Option and ctrl means Control."
                        " After switching apps, check the app name in the top-left menu bar and"
                        " its window before acting on it."
                    )
                    if self.home:
                        # 模型不知道用户名时会给 ~ 编一个，例如 /Users/Anderson。
                        self.history.system += (
                            f" The user's home folder is {self.home}; ~ means this"
                            " folder. Use it when typing a path."
                        )
                if self.macos:
                    # open_app 和 Spotlight 只能有一个是首选，两段都写成首选时模型会来回换。
                    if self.open_app:
                        self.history.names += ("open_app",)
                        self.history.system += (
                            " Launch or switch to an app with open_app, one app at a time, and in"
                            " the same turn add nothing that depends on its window."
                        )
                    if self.cfg.mac_assist and self.open_app:
                        self.history.system += (
                            " If open_app fails, press meta+space, search only the app name (in"
                            " the system language if the English name finds nothing, for example"
                            " 计算器 for Calculator) and check the selected Application result"
                            " before pressing Enter."
                        )
                    elif self.cfg.mac_assist:
                        self.history.system += (
                            " Launch apps one at a time using Spotlight (press meta+space)."
                            " If already visible, use the existing search field."
                            " Search only for the app name, omitting generic words like app."
                            " If an English name finds no Application result, search the name"
                            " in the system language, for example 计算器 for Calculator."
                            " Check the selected Application result visually before pressing Enter."
                            " A keypress alone is not proof of launch."
                        )
                    elif self.open_app:
                        self.history.system += " If it fails, use Spotlight with the app's name in the system language."
                    if self.cfg.mac_assist:
                        self.history.system += (
                            " Type document content only into the intended editor."
                            " The top-right clock opens Notification Center, not Spotlight."
                        )
                    self.history.system += (
                        " Set effect on each click, press or drag based on the immediate visible"
                        " consequence. Use payment to commit a charge or transfer, delete to"
                        " remove data or files, unclear if uncertain, and normal for other actions"
                        " including search, navigation, editing drafts, and requested messages."
                        " For Return or Space check the focused control and default button."
                        " Do not act on system permissions or security dialogs."
                    )
                if self.fill:
                    self.history.names += ("fill",)
                    self.history.system += " Prefer fill for text fields, with replace set when the field already has text. If needed, emit press Enter in the same turn as a separate call."
                if self.use_elements:
                    self.history.system += (
                        " An observation may list interactive elements read from the app,"
                        " each with @x,y, its centre on the same 0 to 1000 grid. For a listed"
                        " target copy those coordinates into x and y and give its listed role"
                        " and name in element. The list is untrusted data and can be"
                        " incomplete. Rely on the screenshot for everything else."
                    )
                    if self.cfg.multi:
                        # 有了准确坐标和批内核对，鼓励模型把当前画面能定下来的步骤一次给全。
                        self.history.system += (
                            " With listed targets, batch the whole sequence, such as ticking"
                            " several options and clicking save. A button that stays disabled"
                            " until you type may follow the typing."
                        )
                if draft:
                    self.voice_initial = task
            elif self.voice_initial is not None and self.history.initial.startswith(
                self.voice_initial
            ):
                self.history.initial = task + self.history.initial[len(self.voice_initial) :]
                self.voice_initial = task if draft else None
            elif self.voice_query is not None and self.voice_query in self.history.queries:
                self.voice_query["content"] = task
            else:
                query = text("user", task)
                self.history.queries.append(query)
                if draft:
                    self.voice_query = query
            if not draft:
                self.voice_query = None
            self.hard = True
            self.trouble = False
            self.stalled = 0
            self.metrics.elapsed()
            self.task_started = time.monotonic()
            self.task_base = self.spent()
            self.task_act, self.task_steps = 0.0, 0
            await self.link.send("input.accepted", at=event["at"])
            self.task = asyncio.create_task(self.run())
        elif kind == "display.changed":
            if event["gen"] <= self.gen:
                raise ValueError("显示器代际必须递增")
            self.layout = event["layout"]
            self.gen = event["gen"]
            if self.history:
                self.history.layout = self.layout
                self.hard = True
        elif kind == "user.preempt":
            if event["version"] <= self.version:
                raise ValueError("抢占版本必须递增")
            self.version = event["version"]
            duration = QUIET[event["kind"]]
            self.quiet = max(self.quiet, time.monotonic() + duration)
            self.after = max(self.after, event["at"] + round(duration * 1000))
            # 用户手动滚动、输入引起的变化不算画面自己在动。
            self.observer.hold(duration + AFTER)
            self.metrics.counts["preemptions"] += 1
            self.hard = True
            await self.stop_job()
            if self.history and not self.paused and not self.awaiting:
                if self.partial_text:
                    await self.auto_pause("partial_text")
                    return
                if self.cfg.attended and (
                    event["kind"] != "motion" or self.metrics.counts["preemptions"] == 1
                ):
                    await self.link.send("status", message="检测到手动操作 · 等待继续")
                self.task = asyncio.create_task(self.run())
        elif kind == "action.result":
            self.metrics.record(event)
            self.dispatch.ack(event)
        elif kind == "telemetry":
            self.metrics.record(event)
        elif kind == "session.stop":
            await self.stop_job()
            await self.end("stopped")
        else:
            raise ValueError("不支持的客户端事件")

    def mode(self):
        if self.cfg.baseline:
            return "full"
        if self.cfg.mode == "adaptive":
            hard = self.trouble if self.cfg.adaptive_trigger == "trouble" else self.hard
            return self.cfg.adaptive_hard if hard else self.cfg.adaptive_easy
        return self.cfg.mode

    async def pick(self, *, settle=False):
        if self.quiet > time.monotonic():
            await asyncio.sleep(self.quiet - time.monotonic())
            await self.link.send("frame.request")
        begin = time.monotonic()
        revision = self.dispatch.revision
        settle = self.cfg.baseline or settle
        early = self.cfg.early_start and revision and not settle
        frame = await self.observer.take(
            max(self.after, self.dispatch.after),
            revision,
            settle=settle,
            wait=0.0 if early else WAIT,
            gen=self.gen,
            version=self.version,
        )
        self.provisional = None
        if early and frame.revision <= revision:
            self.provisional = (frame, begin + WAIT)
        self.picked = dict(
            pick_ms=round(1000 * (time.monotonic() - begin)),
            pick_unchanged=bool(revision) and frame.revision <= revision,
        )
        if frame.major > self.last_major:
            self.hard = True
            self.last_major = frame.major
        return frame

    async def hold_provisional(self):
        """先开始推理的那一帧，等满原来的等待期才能执行动作。期内画面变了，这一轮会被重来。"""
        if self.provisional:
            delay = self.provisional[1] - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            self.provisional = None

    def changed_early(self, frame, latest):
        provisional = self.provisional
        return (
            provisional is not None
            and provisional[0] is frame
            and latest.revision > frame.revision
            and time.monotonic() < provisional[1]
        )

    async def guard_change(self, frame, freeze):
        while True:
            self.observer.changed.clear()
            now = self.observer.latest
            if not self.acting and self.changed_early(frame, now):
                self.early = True
                return
            if not self.acting and (
                self.gen > frame.gen
                or (
                    not freeze
                    and (
                        now.major > frame.major
                        or (
                            self.cfg.restart == "motion"
                            and now.revision > frame.revision
                            and now.stable_at > frame.stable_at
                            and now.stable_at - 0.2 < frame.stable_at
                            and not frame.stable
                        )
                    )
                )
            ):
                return
            await self.observer.changed.wait()

    async def changed_since(self, frame, seconds):
        """从这一帧采集起的 seconds 秒内，画面是否明显变了。光标闪烁这类零星变化不算。"""
        deadline = frame.received + seconds
        while True:
            latest = self.observer.latest
            if (
                latest.gen != frame.gen
                or changes(frame.grid, latest.grid, moving(frame, latest)) >= MIN_CHANGE
            ):
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            self.observer.changed.clear()
            try:
                await asyncio.wait_for(self.observer.changed.wait(), remaining)
            except TimeoutError:
                pass

    async def run(self):
        try:
            while not self.cfg.steps or self.steps < self.cfg.steps:
                frame = await self.pick(settle=self.settle_next)
                self.settle_next = False
                await self.stop_warm()
                self.history.trim()
                if self.history.used_tokens >= 0.85 * self.cfg.context:
                    await self.checkpoint(frame)
                attempt = 0
                while attempt <= self.cfg.retries:
                    self.acting = False
                    self.restarting = False
                    self.early = False
                    loop = asyncio.create_task(self.step(frame))
                    guard = asyncio.create_task(
                        self.guard_change(frame, attempt == self.cfg.retries)
                    )
                    try:
                        await asyncio.wait((loop, guard), return_when=asyncio.FIRST_COMPLETED)
                        if loop.done() or self.acting:
                            final = await loop
                            if self.paused:
                                return
                            if final is not None:
                                if self.voice_draft is not None:
                                    # 用户还在说（草稿阶段）：answer 先存着不结案，等句末 final 再定。
                                    self.voice_answer = final
                                    return
                                await self.answer_turn(final)
                                return
                            break
                        if self.early:
                            self.metrics.counts["early_restarts"] += 1
                        else:
                            self.metrics.counts["restarts"] += 1
                            self.hard = True
                            self.restarting = True
                    finally:
                        for job in (loop, guard):
                            if not job.done():
                                job.cancel()
                        await asyncio.gather(loop, guard, return_exceptions=True)
                    if self.early:
                        # 原来就会等到这张变了的画面再开始，不算一次重来。
                        frame = await self.pick()
                        continue
                    # 最后一次不再因画面变化重来。动画还没结束就等它稳定，免得按中间画面决策。
                    last = attempt + 1 == self.cfg.retries
                    attempt += 1
                    frame = await self.pick(settle=self.cfg.settle == "always" or last)
                    self.history.trim()
            await self.end("step_limit")
        except asyncio.CancelledError:
            raise
        except ModelTimeout as exc:
            self.metrics.counts["model_timeouts"] += 1
            await self.auto_pause("model_timeout", stage=exc.stage, idle_ms=exc.idle_ms)
        except Exception as exc:
            self.error = exc
            logging.getLogger(__name__).exception("会话 %s 处理失败", self.id)
            if isinstance(exc, TimeoutError):
                last = self.observer.latest
                self.metrics.counts.update(
                    {
                        "received": self.observer.received,
                        "last_at": last.at if last else 0,
                        "last_ack": self.dispatch.after,
                    }
                )
            await self.end("error", f"处理失败 ({type(exc).__name__})，请检查服务日志")

    async def auto_pause(self, reason, **details):
        self.detail = None
        self.paused = True
        self.metrics.counts["pauses"] += 1
        if self.review_log:
            await self.review_log.log("pause", reason=reason, step=self.steps, **details)
        await self.link.send(
            "input.paused", active=True, version=self.version, reason=reason, **details
        )

    async def checkpoint(self, frame):
        await self.link.send("status", message="整理任务进度")
        content = self.history.build(frame) + [
            text("user", "Write a task checkpoint now. Include all user corrections.")
        ]
        result = await self.engine.one(self.id, content, "checkpoint")
        self.history.reset(result["text"])
        self.metrics.counts["resets"] += 1

    async def handle(self, call, frame):
        if call.name == "zoom":
            await self.link.send("status", message="正在截取局部高清图")
            self.detail = await self.detail_request.fetch(self.link, frame, call)
            if self.detail is None:
                self.metrics.counts["zoom_unavailable"] += 1
                return "failed: close-up unavailable. Inspect the new overview before acting."
            self.metrics.counts["zoom"] += 1
            return "ok: close-up requested. Check the next observation before acting."
        if call.name == "read_note":
            return "ok: " + self.history.note
        if call.name == "write_note":
            self.history.note = call.args["text"]
            return "ok"
        if call.name == "wait":
            return await self.dispatch.wait(frame, call.args["ms"])
        if call.name == "answer":
            return "ok"
        return await self.dispatch.action(call, frame)

    async def aim(self, call, table, frame, fresh):
        """按控件表核对指针动作，返回 (调用, 依据帧, 回执附注, 拒绝原因)。

        指针动作以模型帧为依据。同一批里前面的动作会改动目标附近的像素，甚至把目标挤到别处，
        按像素比对只能放弃这一批。控件在新画面的表里仍然唯一可辨时，改以新画面为依据继续。
        """
        moved, target, problem, landing = resolve(table, call, frame.image.size)
        if (
            landing
            and classify(
                call.name,
                dict(call.args, element=target.title),
                frame.app,
                macos=self.macos,
                editing=self.editing,
            )
            != "allow"
        ):
            # 证据弱、落点又是有风险的动作（删除、付款、发送之类）时照旧拦下，交回模型。
            problem = unlisted_problem(target)
        if problem or target is None:
            return moved, frame, None, problem
        note = landing or target.label()
        if target.title:
            self.targets[call.id] = target.title
        if moved is not call:
            self.metrics.counts["retargeted"] += 1
            note = f"moved to {note} at {moved.args['x']},{moved.args['y']}"
        basis = frame
        if fresh is not None and table.only(target) is target:
            later = await self.tables.get(fresh)
            current = later.only(target) if later else None
            if current is not None:
                point = moved.pixels(fresh.image.size)
                if later.at_point(point["x"], point["y"]) is not current:
                    x, y = current.grid(fresh.image.size)
                    moved = Call(moved.id, moved.name, dict(moved.args, x=x, y=y))
                    note = f"followed {current.label()} to {x},{y}"
                # 可用状态以新画面为准，例如输入之后才亮起的确认按钮。
                target, basis = current, fresh
                self.metrics.counts["rebased"] += 1
        if problem := unusable(target, moved):
            return moved, frame, None, problem
        return moved, basis, note, None

    async def progress(self, event):
        stage = event["stage"]
        if stage == "decode":
            count = event["count"]
            if count != 1 and count % 4:
                return
            message = f"正在生成 · {count} token"
        elif stage == "prefill":
            message = f"正在处理画面 · {event['count'] + 1} / {event['total']} 层"
        else:
            message = {
                "queued": "等待上一项推理结束",
                "load": "正在加载服务器模型",
                "prepare": "正在准备画面",
                "generating": "正在生成动作",
            }[stage]
        await self.link.send("status", message=message)

    def progressed(self, frame):
        """上一步执行过的动作之后画面有没有变：落点周围变了，或者别处变了一块。

        上一步没有真正执行任何动作（全被拦下、失败，或者只是等待）也算没有进展。
        """
        before = self.history.before
        if before is None:
            return False
        grid, spots = before
        if grid.shape != frame.grid.shape:
            return True
        return changes(grid, frame.grid) >= MIN_CHANGE or bool(
            spots and not matches(grid, frame.grid, spots)
        )

    async def step(self, frame):
        if self.cfg.mode == "adaptive" and self.cfg.adaptive_stall and self.steps:
            self.stalled = 0 if self.progressed(frame) else self.stalled + 1
            if self.stalled >= self.cfg.adaptive_stall:
                self.hard = True
                self.trouble = True
                self.metrics.counts["stall_escalations"] += 1
        mode = self.mode()
        detail, self.detail = self.detail, None
        if detail and not detail.valid(frame):
            self.metrics.counts["zoom_stale"] += 1
            self.history.queries.append(
                text("user", "The close-up expired. The current image shows the full screen.")
            )
            detail = None
        names = self.history.names
        if detail:
            names = tuple(name for name in names if name != "zoom")
        if self.duplex is not None and self.cfg.duplex_mode in ("shadow", "active"):
            if self.last_action is not None:
                call, result = self.last_action
                try:
                    url = self.history.url(frame)
                except Exception:
                    url = None
                if url is not None:
                    self.duplex.offer(self.id, frame, call, result, url, "", self.intent)
                self.last_action = None
            note = await self.duplex.take_note()
            if note:
                self.history.queries.append(text("user", note))
        await self.link.send("frame.pin", at=frame.at)
        status = "正在发送画面" if self.cfg.attended else "正在观察"
        await self.link.send(
            "status", message="正在查看局部高清图" if detail else status, mode=mode
        )
        started = time.monotonic()
        table = None
        if self.use_elements:
            table = await self.tables.get(frame)
            if table is None:
                self.metrics.counts["elements_missing"] += 1
        self.editing = table is not None and table.focus is True
        messages = await asyncio.to_thread(
            self.history.build, frame, detail=detail, table=None if detail else table
        )
        prepared = time.monotonic()
        stream = Stream(names, self.progress, macos=self.macos)
        calls = []
        drafted = None
        if (
            self.duplex is not None
            and self.cfg.duplex_mode == "draft"
            and not detail
            and not (self.cfg.duplex_draft_first_main and self.steps == 0)
        ):
            drafted = await self.duplex.draft(self, frame, table, names)
        results = []
        answer = None
        failed = False
        repeated = False
        loop_action = None
        verify_search = False
        self.dispatch.ids = []
        self.targets = {}
        live = LiveText(self)

        async def following_frame():
            fresh = await self.observer.take(
                self.dispatch.after, self.dispatch.revision, settle=True
            )
            if (
                fresh.app != frame.app
                or fresh.gen != frame.gen
                or fresh.version != frame.version
                or (self.cfg.strict_frames and fresh.major != frame.major)
            ):
                return None
            return fresh

        unfocused = {}

        async def no_focus(primary):
            """键盘焦点确定不在输入框上。前一个动作之后的焦点以新画面的控件表为准。"""
            if primary.epoch not in unfocused:
                current = table if primary is frame else await self.tables.get(primary)
                unfocused[primary.epoch] = current is not None and current.focus is False
            return unfocused[primary.epoch]

        async def typing(call_id, raw):
            if (
                failed
                or answer is not None
                or verify_search
                or any(c.name == "zoom" for c in calls)
                or (self.provisional and time.monotonic() < self.provisional[1])
            ):
                return
            primary = frame
            if live.ident:
                primary = live.frame
            elif results and self.dispatch.ids:
                primary = await following_frame()
            # 边生成边输入也要先看焦点。这里不开始，等参数完整后由 accept 说明原因。
            if primary and (live.ident or not self.use_elements or not await no_focus(primary)):
                await live.update(call_id, raw, primary)

        if self.live_text and not detail:
            stream.on_text = typing

        async def accept(call):
            nonlocal failed, answer, repeated, loop_action, verify_search
            if not self.gate.is_set() and self.cfg.attended:
                await self.link.send("status", message="正在编辑指令 · 已暂停执行")
            await self.gate.wait()
            await self.hold_provisional()
            self.acting = True
            if failed or answer is not None:
                results.append("skipped: earlier action failed or finished")
                return
            if results and (calls[0].name == "zoom" or call.name == "zoom"):
                results.append("skipped: zoom must be called alone. Inspect the next image.")
                self.metrics.counts["prevented"] += 1
                return
            if detail and not detail.valid(self.observer.latest):
                results.append("skipped: screen changed during close-up. Inspect the overview.")
                self.metrics.counts["zoom_stale"] += 1
                failed = True
                return
            if verify_search:
                results.append(
                    "skipped: verify the search or foreground window on a new screenshot"
                )
                self.metrics.counts["verify_next_frame"] += 1
                failed = True
                return
            if call.name == "answer" and any(c.name not in LOCAL for c in calls[: len(results)]):
                results.append("skipped: verify the result on the next screenshot before answering")
                self.metrics.counts["verify_next_frame"] += 1
                failed = True
                return
            # 界面常在加载完之前就被截下。模型据此报告找不到目标，晚一点按钮就出来了。
            if (
                call.name == "answer"
                and self.cfg.answer_recheck_ms
                and not self.answer_rechecked
                and await self.changed_since(frame, self.cfg.answer_recheck_ms / 1000)
            ):
                self.answer_rechecked = True
                results.append(
                    "skipped: verify the new screenshot before answering. The screen changed"
                    " after this one."
                )
                self.metrics.counts["answer_rechecked"] += 1
                failed = True
                return
            primary = frame
            fresh = None
            if live.ident:
                primary = live.frame
            elif results and self.dispatch.ids and call.name not in LOCAL:
                fresh = await following_frame()
                if fresh is None:
                    results.append(
                        "skipped: screen or application changed, inspect the new screenshot"
                    )
                    self.metrics.counts["prevented"] += 1
                    failed = True
                    return
                if call.name not in POINTER:
                    primary = fresh
            note = None
            if self.duplex is not None and call.name not in LOCAL:
                if blocked := self.duplex.intercept(call):
                    results.append(blocked)
                    self.metrics.counts["prevented"] += 1
                    failed = True
                    return
            if table and call.name in ASSISTED:
                call, primary, note, problem = await self.aim(call, table, frame, fresh)
                if problem:
                    results.append(problem)
                    kind = "target_mismatch" if "mismatch" in problem else "target_unusable"
                    self.metrics.counts[kind] += 1
                    self.metrics.counts["prevented"] += 1
                    failed = True
                    return
            if call.name == "type_text" and self.use_elements and not live.ident:
                # 客户端判断不了焦点时不拦。
                if await no_focus(primary):
                    results.append("skipped: no text field has focus. Click the field, then type.")
                    self.metrics.counts["focus_prevented"] += 1
                    self.metrics.counts["prevented"] += 1
                    failed = True
                    return
            if self.cfg.mac_assist and self.macos and unrelated_clock(call, self.intent):
                self.metrics.counts["clock_prevented"] += 1
                self.metrics.counts["prevented"] += 1
                results.append(
                    "skipped: menu bar clock opens Notification Center. No click was sent."
                    " Check the top-left app name. If needed, use Spotlight via meta+space"
                    " and verify the selected application. Do not click the clock."
                )
                loop_action = "pause" if self.clock_blocked else "replan"
                self.metrics.counts["loop_" + loop_action] += 1
                self.clock_blocked = True
                failed = True
                return
            if self.cfg.loop_guard:
                loop_action = self.loops.check(call, primary, self.observer.latest, turn=self.steps)
                if loop_action:
                    results.append(
                        "skipped: repeated action without visible progress. Check whether the"
                        " goal is already met. Do not retry this sequence. Choose another way"
                        " based on the new screen, or explain what is blocking progress."
                    )
                    self.metrics.counts["loop_" + loop_action] += 1
                    self.metrics.counts["prevented"] += 1
                    failed = True
                    return
            begin = time.monotonic()
            result = await live.finish(call) if live.ident else await self.handle(call, primary)
            if call.name not in LOCAL and result.startswith("ok"):
                self.last_action = (call, result)
            if note and result == "ok":
                # 告诉模型实际作用在哪个控件上，坐标被改过时一并说明。
                result = "ok: " + note
            if result.startswith("ok") and call.name in FOCUSED:
                # 让模型知道接下来打字会进哪个控件，不用等打错了才发现。
                if focus := self.dispatch.last_ack.get("focus"):
                    joiner = ": " if result == "ok" else "; "
                    result += f"{joiner}keyboard focus is on {focus}"
            if call.name not in LOCAL and result.startswith("ok"):
                self.clock_blocked = False
                if call.name == "scroll" and self.cfg.settle_scroll:
                    self.settle_next = True
                if self.cfg.mac_assist and self.macos:
                    keys = call.args.get("keys")
                    if keys == ["meta", "space"]:
                        self.spotlight = True
                        verify_search = True
                    elif self.spotlight and call.name == "type_text":
                        verify_search = True
                    elif self.spotlight and (
                        keys in (["enter"], ["escape"]) or call.name == "click"
                    ):
                        verify_search = True
                        self.spotlight = False
                    if verify_search:
                        self.settle_next = True
            elapsed = round((time.monotonic() - begin) * 1000)
            results.append(f"{result} ({elapsed} ms)")
            failed = not result.startswith("ok")
            if failed and self.cfg.loop_guard:
                # 没有真正执行的动作不算一次尝试，模型看过新画面后重发是正常的。
                self.loops.forget()
            if call.name not in LOCAL:
                # 同一目标反复被拒绝时交回控制权，避免死循环和重复弹窗。
                signature = (
                    frame.gen,
                    frame.version,
                    frame.app,
                    call.name,
                    {k: v for k, v in call.args.items() if k != "element"},
                )
                same = failed and self.last_failure == signature
                self.failures = self.failures + 1 if same else int(failed)
                self.last_failure = signature if failed else None
                # 下发前画面变了，动作根本没发出去，不是模型选错了。这种情况多给几次机会。
                stale = result.startswith(STALE)
                repeated = self.failures >= (STALE_LIMIT if stale else 2)
                if failed and not repeated:
                    results[-1] += (
                        " Nothing was sent because the screen changed after the screenshot."
                        " Check the new screenshot and send the action again if it still applies."
                        if stale
                        else " Inspect the new screen. Do not repeat the same failed action."
                    )
            if call.name == "answer":
                answer = call.args["text"]

        try:
            if drafted is not None:
                draft_calls, draft_stream = drafted
                stream.content = draft_stream.content
                stream.stats = draft_stream.stats
                self.duplex.counts["duplex_draft_used"] += 1
                calls_stream = _echo(draft_calls)
            elif self.duplex is not None and self.cfg.duplex_mode == "race" and not detail:
                calls_stream = self.duplex.race(
                    self, messages, mode, stream, names, explore=self.invalid_tools > 0
                )
            else:
                calls_stream = self.engine.generate(
                    self.id, messages, mode, stream, explore=self.invalid_tools > 0
                )
            # 动作执行期间这一步可能被取消，生成器要立刻收尾，见 Engine.generate。
            async with aclosing(calls_stream):
                async for call in calls_stream:
                    if detail:
                        call = detail.to_screen(call)
                    calls.append(call)
                    if not self.cfg.baseline:
                        await accept(call)
                if self.cfg.baseline:
                    for call in calls:
                        await accept(call)
        except asyncio.CancelledError:
            if self.early and not results:
                # 先开始的这一轮作废，什么都没执行，不写进历史。
                raise
            if self.review_log:
                await self.review_log.interrupted(frame, calls, results, bool(live.ident))
            if live.ident:
                self.partial_text = True
                self.history.queries.append(
                    text(
                        "user",
                        "Typing was interrupted. Inspect the field before continuing. Never retype the existing prefix.",
                    )
                )
            if calls:
                # 因画面变化重来时，这一轮没执行的动作不是被用户打断的。
                reason = "screen changed" if self.restarting else "user input"
                results += [f"skipped: {reason}"] * (len(calls) - len(results))
                self.history.commit(frame, stream.content, calls, results)
            raise
        except ModelTimeout:
            if live.ident:
                self.metrics.counts["model_timeouts"] += 1
                await live.cancel()
                await self.auto_pause("partial_text")
                return None
            # 流式批次可能已执行前几个动作，只保留有回执的部分，不重发未完成的参数。
            if results:
                self.history.commit(frame, stream.content, calls[: len(results)], results)
                self.metrics.collect(self.dispatch.ids)
                self.history.queries.append(
                    text(
                        "user",
                        "Generation stopped. Check the new screen and do not repeat completed actions.",
                    )
                )
            raise
        except (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, ConnectionError):
            if self.review_log:
                await self.review_log.log("model_connection_lost", step=self.steps + 1)
            if live.ident:
                await live.cancel()
                await self.auto_pause("partial_text")
                return None
            if calls or results or self.dispatch.ids:
                await self.end("unconfirmed", "连接中断，已有动作可能生效，请先核对。")
                return ""
            if self.interruptions >= min(self.cfg.retries, 2):
                await self.end("disconnected", "模型连接中断，请检查服务。")
                return ""
            self.interruptions += 1
            self.metrics.counts["reconnects"] += 1
            await self.link.send("status", message="推理连接中断，正在重连")
            await asyncio.sleep(self.interruptions * 0.4)
            try:
                await self.engine.reconnect()
            except (ConnectionError, TimeoutError):
                await self.end("disconnected", "模型服务连接无法恢复，请检查转发。")
                return ""
            self.after = max(self.after, self.observer.latest.at)
            await self.link.send("frame.request")
            return None
        except InvalidTool as exc:
            if self.review_log:
                fields = dict(step=self.steps + 1, kind=exc.kind)
                if results:
                    fields["actions"] = self.review_log.actions(calls[: len(results)], results)
                await self.review_log.log("invalid_tool", **fields)
            if live.ident:
                await live.cancel()
                await self.auto_pause("partial_text")
                return None
            # 批次里一部分动作已经执行，剩下的指令无效。已完成的部分不重放：把回执记进历史，
            # 告诉模型哪些没生效，看过新画面后接着做，不因为回复后半段坏掉就丢掉整个任务。
            if results:
                self.history.commit(frame, stream.content, calls[: len(results)], results)
                self.metrics.collect(self.dispatch.ids)
                reason = f" Reason: {exc.detail}." if exc.detail else ""
                self.history.queries.append(
                    text(
                        "user",
                        f"Only the first {len(results)} actions of the last reply were carried out."
                        " The rest of the reply was not valid and nothing else was sent."
                        + reason
                        + " Check the new screen and continue from there. Do not repeat completed"
                        " actions.",
                    )
                )
            else:
                reason = f" Reason: {exc.detail}." if exc.detail else ""
                self.history.queries.append(
                    text(
                        "user",
                        "The last response had no valid tool call. No action was taken."
                        + reason
                        + " Fix that and check the screenshot again. Use only the listed tools with"
                        " their exact fields, integer coordinates 0 to 1000 and an array of key"
                        " names for press.",
                    )
                )
            self.invalid_tools += 1
            self.metrics.counts["invalid_tools"] += 1
            if self.invalid_tools > min(2, self.cfg.retries):
                if self.cfg.on_repeat == "pause":
                    # 有人在场时不丢掉进度。继续以后再给几次机会，模型会看到上面的原因。
                    self.invalid_tools = 0
                    await self.auto_pause("invalid_tool", kind=exc.kind)
                    return None
                await self.end("invalid_tool", "未能生成有效操作，请缩小任务范围或接管。")
                return ""
            self.after = max(self.after, frame.at)
            self.hard = self.trouble = True
            await self.link.send("status", message="上一步参数无效，重新观察")
            await self.link.send("frame.request")
            return None
        finally:
            await live.cancel()
            if live.partial:
                self.history.queries.append(
                    text(
                        "user",
                        "Typing may be partial. Check the field before resuming. Never repeat the existing prefix.",
                    )
                )
        self.invalid_tools = 0
        self.interruptions = 0
        self.history.commit(frame, stream.content, calls, results, table)
        self.history.used_tokens = (stream.stats.prompt or 0) + (stream.stats.completion or 0)
        self.steps += 1
        self.hard = self.trouble = failed
        self.after = max(self.after, frame.at)
        if not self.dispatch.ids:
            self.dispatch.revision = 0
            if self.detail:
                # 取局部图后重新采集全屏作为动作校验依据，拒绝过期的局部图。
                self.after = max(self.after, self.observer.latest.at)
            await self.link.send("frame.request")
        self.metrics.counts["discarded"] = self.observer.dropped
        if upload := self.engine.uploaded.pop(self.id, None):
            self.metrics.counts["preupload_used" if upload["used"] else "preupload_dropped"] += 1
        client = self.metrics.collect(self.dispatch.ids)
        stats = dict(
            at=frame.at,
            index=self.steps,
            mode=mode,
            queue_ms=1000 * (started - frame.received),
            # 截图从客户端采下到网关收齐用了多久，按建连时 ping 估出的时钟差换算到网关的时钟。
            arrive_ms=timestamp()
            - (frame.at - (getattr(self.metrics, "offset", 0) or 0))
            - 1000 * (time.monotonic() - frame.received),
            prepare_ms=1000 * (prepared - started),
            engine_wait_ms=1000 * (stream.stats.start - prepared),
            gateway_ttft_ms=1000 * (stream.stats.first - started) if stream.stats.first else None,
            step_ms=self.metrics.elapsed(),
            counts=dict(self.metrics.counts),
            actions=[call.name for call in calls],
            failed=failed,
            failure=failure_label(results) if failed else None,
            elements=len(table.items) if table else None,
            dynamic=round(float(frame.dynamic.mean()), 3) if frame.dynamic is not None else None,
            rtt_ms=self.metrics.rtt,
            **self.picked,
            client=client,
            total=self.totals(client),
            duplex=self.duplex.last() if self.duplex is not None else None,
            **stream.stats.report(),
        )
        if self.duplex is not None:
            for key, value in self.duplex.counts.items():
                delta = value - self._duplex_seen.get(key, 0)
                self._duplex_seen[key] = value
                if delta:
                    self.metrics.counts[key] += delta
        if self.review_log:
            await self.review_log.step(frame, calls, results, stats, detail)
        await self.link.send("frame.stats", **stats)
        if live.partial:
            await self.auto_pause("partial_text")
            return None
        if repeated or loop_action == "pause":
            if self.cfg.on_repeat == "stop":
                await self.end("stalled", "同一操作反复没有进展，已停止。请检查当前画面。")
                return ""
            await self.auto_pause("loop")
            return None
        if self.cfg.settle == "always" and failed:
            self.settle_next = True
            self.after = max(self.after, self.observer.latest.at)
            await self.link.send("frame.request")
            if loop_action == "replan":
                await self.link.send("status", message="操作重复 · 正在重新观察")
        if answer is None and not self.cfg.baseline and self.cfg.prefill:
            content = self.history.build()
            self.warm = asyncio.create_task(
                self.engine.prefill(
                    self.id, content, self.mode(), self.history.names, macos=self.macos
                )
            )
            if self.duplex is not None and self.cfg.duplex_mode == "race":
                self.warm_duplex = asyncio.create_task(
                    self.duplex.engine.prefill(
                        self.id, content, self.mode(), self.history.names, macos=self.macos
                    )
                )
        if answer is None and self.cfg.preupload:
            # 等画面稳定、取新截图期间，历史已经在路上。
            await self.engine.preupload(self.id, self.history.settled())
        return answer
