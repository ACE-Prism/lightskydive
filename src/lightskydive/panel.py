import asyncio
import json
import math
import os
import time
from pathlib import Path

import AppKit as A
import objc
import Quartz as Q
from objc import super

from .recent import Recent, label
from .telemetry import timing_line

HEIGHT = 92
# 任务进行中缩成底部居中的小条，只留状态、语音、暂停和停止。截图里浮窗涂成灰块，越小挡住的越少。
PILL = (296, 40)
# 历史展开时列出的条数和每行高度。
SHOWN = 8
ROW = 24
# 删除这类动作先停这么久再继续，期间点「拒绝」或动鼠标键盘就停下，没人拦就照做。
PACED = 3.0
# 浮窗圆角；收起成小条时改成胶囊（高的一半）。
RADIUS = 16
# 任务回答的置顶小卡片：宽度和自动收起的秒数。
NOTE_WIDTH = 460
NOTE_SECONDS = 25.0
# 发行版的精简浮窗：只有输入框、语音和发送，运行时缩成一排图标。
MINIMAL_WIDTH = 380
MINIMAL_HEIGHT = 46


def outcome(reason):
    """任务结束后的状态文本（回答正文在置顶小卡片里，不在主浮窗上）。"""
    return {
        "answered": "已完成",
        "stopped": "已停止",
        "step_limit": "已到步数上限",
        "invalid_input": "输入未通过检查",
        "interrupted": "已中断",
    }.get(reason, "任务结束")


def position_file():
    state = os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state"
    return Path(state) / "lightskydive" / "panel.json"


def load_center():
    """上次拖动后记下的窗口中心；没有或读不出时返回 None。"""
    try:
        data = json.loads(position_file().read_text(encoding="utf-8"))
        return float(data["x"]), float(data["y"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_center(center):
    path = position_file()
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump({"x": center[0], "y": center[1]}, out)
        os.replace(temporary, path)
    except OSError:
        pass


class DraggableGlass(A.NSVisualEffectView):
    def mouseDownCanMoveWindow(self):
        return True


def glass(frame, radius):
    """暗色 HUD 毛玻璃底：浮窗和回答卡片都用它。按住空白处可以拖动浮窗。"""
    view = DraggableGlass.alloc().initWithFrame_(frame)
    view.setMaterial_(A.NSVisualEffectMaterialHUDWindow)
    view.setBlendingMode_(A.NSVisualEffectBlendingModeBehindWindow)
    view.setState_(A.NSVisualEffectStateActive)
    view.setWantsLayer_(True)
    view.layer().setCornerRadius_(radius)
    view.layer().setMasksToBounds_(True)
    view.setAutoresizingMask_(A.NSViewWidthSizable | A.NSViewHeightSizable)
    return view


def dark(window):
    window.setAppearance_(A.NSAppearance.appearanceNamed_(A.NSAppearanceNameDarkAqua))
    return window


async def pump(app, closing):
    while not closing.is_set():
        with objc.autorelease_pool():
            while True:
                event = app.nextEventMatchingMask_untilDate_inMode_dequeue_(
                    A.NSEventMaskAny, A.NSDate.distantPast(), A.NSDefaultRunLoopMode, True
                )
                if not event:
                    break
                app.sendEvent_(event)
            app.updateWindows()
        await asyncio.sleep(0.008)


def application():
    app = A.NSApplication.sharedApplication()
    app.setActivationPolicy_(A.NSApplicationActivationPolicyAccessory)
    app.finishLaunching()
    return app


class CommandWindow(A.NSPanel):
    def canBecomeKeyWindow(self):
        return True

    def performKeyEquivalent_(self, event):
        # 辅助面板没有系统编辑菜单，将常用编辑命令交给当前文本编辑器。
        editor = self.firstResponder()
        if (
            event.modifierFlags() & A.NSEventModifierFlagDeviceIndependentFlagsMask
            == A.NSEventModifierFlagCommand
            and isinstance(editor, A.NSTextView)
        ):
            command = {"a": "selectAll:", "v": "paste:", "c": "copy:", "x": "cut:"}.get(
                (event.charactersIgnoringModifiers() or "").lower()
            )
            if command:
                return A.NSApplication.sharedApplication().sendAction_to_from_(
                    command, editor, self
                )
        return super().performKeyEquivalent_(event)


class SummaryWindow(A.NSPanel):
    def canBecomeKeyWindow(self):
        return False


class Summary(A.NSObject):
    """任务回答的置顶小卡片：屏幕顶部居中，显示本轮 summary 文本，可拖动、可关闭。

    过一会儿自动收起；开始下一轮动作时也会收起。
    """

    window = None
    title = None
    label = None
    close_btn = None
    timer = None

    @objc.python_method
    def build(self):
        width = NOTE_WIDTH
        window = SummaryWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            ((0, 0), (width, 60)),
            A.NSWindowStyleMaskBorderless | A.NSWindowStyleMaskNonactivatingPanel,
            A.NSBackingStoreBuffered,
            False,
        )
        window.setLevel_(A.NSFloatingWindowLevel)
        window.setCollectionBehavior_(
            A.NSWindowCollectionBehaviorCanJoinAllSpaces
            | A.NSWindowCollectionBehaviorFullScreenAuxiliary
        )
        window.setHidesOnDeactivate_(False)
        window.setReleasedWhenClosed_(False)
        window.setBackgroundColor_(A.NSColor.clearColor())
        window.setOpaque_(False)
        window.setHasShadow_(True)
        window.setMovableByWindowBackground_(True)
        dark(window)
        view = glass(((0, 0), (width, 60)), 14)
        window.setContentView_(view)
        self.title = A.NSTextField.labelWithString_("LightSkyDive · 回答")
        self.title.setFont_(A.NSFont.systemFontOfSize_weight_(11, A.NSFontWeightSemibold))
        self.title.setTextColor_(A.NSColor.secondaryLabelColor())
        view.addSubview_(self.title)
        self.label = A.NSTextField.wrappingLabelWithString_("")
        self.label.setFont_(A.NSFont.systemFontOfSize_(13.5))
        self.label.setTextColor_(A.NSColor.labelColor())
        self.label.setSelectable_(False)
        view.addSubview_(self.label)
        symbol = A.NSImage.imageWithSystemSymbolName_accessibilityDescription_("xmark", "关闭")
        symbol = symbol.imageWithSymbolConfiguration_(
            A.NSImageSymbolConfiguration.configurationWithPointSize_weight_(
                11, A.NSFontWeightSemibold
            )
        )
        self.close_btn = A.NSButton.buttonWithImage_target_action_(symbol, self, "close:")
        self.close_btn.setBordered_(False)
        self.close_btn.setToolTip_("关闭")
        self.close_btn.setImagePosition_(A.NSImageOnly)
        self.close_btn.setAlignment_(A.NSTextAlignmentCenter)
        self.close_btn.setContentTintColor_(A.NSColor.secondaryLabelColor())
        view.addSubview_(self.close_btn)
        self.window = window

    @objc.python_method
    def show(self, text, title="LightSkyDive · 回答"):
        text = text.strip()
        if not text:
            return
        if self.window is None:
            self.build()
        self.title.setStringValue_(title)
        pad = 16
        width = NOTE_WIDTH
        attrs = {A.NSFontAttributeName: A.NSFont.systemFontOfSize_(13.5)}
        attributed = A.NSAttributedString.alloc().initWithString_attributes_(text, attrs)
        rect = attributed.boundingRectWithSize_options_context_(
            (width - 2 * pad, 600), A.NSStringDrawingUsesLineFragmentOrigin, None
        )
        body = math.ceil(rect.size.height) + 2
        height = pad + 16 + 4 + body + pad
        self.label.setStringValue_(text)
        self.label.setFrame_(((pad, pad), (width - 2 * pad, body)))
        self.title.setFrame_(((pad, height - pad - 16), (width - 2 * pad - 26, 16)))
        self.close_btn.setFrame_(((width - 10 - 24, height - 10 - 24), (24, 24)))
        if self.window.isVisible():
            # 用户可能把它拖走过：重新显示时留在原地。
            origin = self.window.frame().origin
            x, y = origin.x, origin.y
        else:
            screen = A.NSScreen.mainScreen().visibleFrame()
            x = screen.origin.x + (screen.size.width - width) / 2
            y = screen.origin.y + screen.size.height - height - 14
        self.window.setFrame_display_(((x, y), (width, height)), True)
        self.window.orderFrontRegardless()
        if self.timer is not None:
            self.timer.cancel()
        try:
            self.timer = asyncio.get_running_loop().call_later(NOTE_SECONDS, self.hide)
        except RuntimeError:
            self.timer = None

    @objc.python_method
    def hide(self):
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        if self.window is not None:
            self.window.orderOut_(None)

    def close_(self, sender):
        self.hide()


class Panel(A.NSObject):
    @objc.python_method
    def setup(self, closing, *, voice=False, minimal=False):
        self.closing = closing
        self.client = None
        self.last = ""
        self.ongoing = set()
        self.voice = None
        self.speaker = None
        self.input_active = False
        self.pending = None
        self.recent = Recent()
        self.rows = []
        self.summary = Summary.alloc().init()
        self.minimal = minimal
        self.prompting = False
        self.quit_btn = None
        screen = A.NSScreen.mainScreen().visibleFrame()
        w = min(MINIMAL_WIDTH if minimal else 600, screen.size.width - 24)
        height = MINIMAL_HEIGHT if minimal else HEIGHT
        # 当前模式的常态窗口高度（精简版 46，完整版 92）。历史列表和收起都要按它来。
        self.base_height = height
        # 默认底部居中；拖过之后按上次记下的中心摆。
        default = (screen.origin.x + screen.size.width / 2, screen.origin.y + 28 + height / 2)
        center = load_center() or default
        origin = (center[0] - w / 2, center[1] - height / 2)
        self.window = CommandWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            (origin, (w, height)),
            A.NSWindowStyleMaskBorderless | A.NSWindowStyleMaskNonactivatingPanel,
            A.NSBackingStoreBuffered,
            False,
        )
        self.window.setDelegate_(self)
        self.window.setLevel_(A.NSFloatingWindowLevel)
        self.window.setCollectionBehavior_(
            A.NSWindowCollectionBehaviorCanJoinAllSpaces
            | A.NSWindowCollectionBehaviorFullScreenAuxiliary
        )
        self.window.setHidesOnDeactivate_(False)
        self.window.setReleasedWhenClosed_(False)
        self.window.setTitle_("LightSkyDive · Mac 桌面")
        self.window.setMovableByWindowBackground_(True)
        self.window.setBackgroundColor_(A.NSColor.clearColor())
        self.window.setOpaque_(False)
        self.window.setHasShadow_(True)
        dark(self.window)
        self.view = glass(((0, 0), (w, height)), RADIUS)
        self.window.setContentView_(self.view)
        if minimal:
            self.status = A.NSTextField.labelWithString_("正在连接")
            self.status.setFont_(A.NSFont.systemFontOfSize_(12.5))
            self.status.setTextColor_(A.NSColor.secondaryLabelColor())
            self.status.setLineBreakMode_(A.NSLineBreakByTruncatingTail)
            self.status.setHidden_(True)
            self.view.addSubview_(self.status)
            self.timing = A.NSTextField.labelWithString_("")
            self.timing.setHidden_(True)
            self.view.addSubview_(self.timing)
            submit_x = w - 10 - 28
            mic_x = submit_x - 4 - 28
            field_width = (mic_x if voice else submit_x) - 8 - 10
            self.field = A.NSTextField.alloc().initWithFrame_(((10, 6), (field_width, 34)))
            self.field.setControlSize_(A.NSControlSizeLarge)
            self.field.setBezelStyle_(A.NSTextFieldRoundedBezel)
            self.field.cell().setUsesSingleLineMode_(True)
            self.field.cell().setScrollable_(True)
            self.field.setFont_(A.NSFont.systemFontOfSize_(14))
            self.field.setPlaceholderString_("输入桌面任务")
            self.field.setAccessibilityLabel_("桌面任务")
            self.field.setDelegate_(self)
            self.field.setTarget_(self)
            self.field.setAction_("submit:")
            self.field.setEnabled_(False)
            self.view.addSubview_(self.field)
            self.mic = self.button("mic", "语音输入", "speak:", mic_x, 9)
            self.mic.setHidden_(not voice)
            self.submit_btn = self.button(
                "arrow.up.circle.fill", "执行任务", "submit:", submit_x, 9, 22
            )
            self.submit_btn.setEnabled_(False)
            self.submit_btn.setContentTintColor_(A.NSColor.systemTealColor())
            self.pause_btn = self.button("pause.circle", "暂停接管", "pause:", 0, 0)
            self.pause_btn.setEnabled_(False)
            self.pause_btn.setHidden_(True)
            self.stop_btn = self.button("stop.circle", "立即停止", "stop:", 0, 0)
            self.stop_btn.setEnabled_(False)
            self.stop_btn.setHidden_(True)
            self.stop_btn.setContentTintColor_(A.NSColor.systemRedColor())
            self.quit_btn = self.button("xmark", "关闭", "quit:", 0, 0)
            self.quit_btn.setHidden_(True)
            self.history_btn = self.button("clock.arrow.circlepath", "历史任务", "history:", 0, 0)
            self.history_btn.setHidden_(True)
            self.decline_btn = self.button("xmark.circle", "拒绝", "decline:", 0, 0)
            self.decline_btn.setHidden_(True)
            self.approve_btn = self.button("checkmark.circle", "允许这一次", "approve:", 0, 0)
            self.approve_btn.setContentTintColor_(A.NSColor.systemTealColor())
            self.approve_btn.setHidden_(True)
        else:
            brand = A.NSTextField.labelWithString_("LightSkyDive")
            brand.setFont_(A.NSFont.boldSystemFontOfSize_(13.5))
            brand.setFrame_(((14, 64), (110, 20)))
            self.view.addSubview_(brand)
            self.status = A.NSTextField.labelWithString_("正在连接")
            self.status.setFrame_(((126, 64), (w - 126 - 138, 20)))
            self.status.setFont_(A.NSFont.systemFontOfSize_(12.5))
            self.status.setTextColor_(A.NSColor.secondaryLabelColor())
            self.status.setLineBreakMode_(A.NSLineBreakByTruncatingTail)
            self.view.addSubview_(self.status)
            # 当前任务的累计耗时，每做完一步更新一次。
            self.timing = A.NSTextField.labelWithString_("")
            self.timing.setFrame_(((14, 45), (w - 28, 13)))
            self.timing.setFont_(
                A.NSFont.monospacedDigitSystemFontOfSize_weight_(10.5, A.NSFontWeightRegular)
            )
            self.timing.setTextColor_(A.NSColor.tertiaryLabelColor())
            self.timing.setLineBreakMode_(A.NSLineBreakByTruncatingTail)
            self.view.addSubview_(self.timing)
            width = w - (94 if voice else 60)
            self.field = A.NSTextField.alloc().initWithFrame_(((12, 6), (width, 34)))
            self.field.setControlSize_(A.NSControlSizeLarge)
            self.field.setBezelStyle_(A.NSTextFieldRoundedBezel)
            self.field.cell().setUsesSingleLineMode_(True)
            self.field.cell().setScrollable_(True)
            self.field.setFont_(A.NSFont.systemFontOfSize_(14))
            self.field.setPlaceholderString_("输入桌面任务")
            self.field.setAccessibilityLabel_("桌面任务")
            self.field.setDelegate_(self)
            self.field.setTarget_(self)
            self.field.setAction_("submit:")
            self.field.setEnabled_(False)
            self.view.addSubview_(self.field)
            self.mic = self.button("mic", "语音输入", "speak:", w - 74, 9)
            self.mic.setHidden_(not voice)
            self.submit_btn = self.button(
                "arrow.up.circle.fill", "执行任务", "submit:", w - 40, 9, 22
            )
            self.submit_btn.setEnabled_(False)
            self.submit_btn.setContentTintColor_(A.NSColor.systemTealColor())
            self.pause_btn = self.button("pause.circle", "暂停接管", "pause:", w - 100, 60)
            self.pause_btn.setEnabled_(False)
            self.stop_btn = self.button("stop.circle", "立即停止", "stop:", w - 70, 60)
            self.stop_btn.setEnabled_(False)
            self.stop_btn.setContentTintColor_(A.NSColor.systemRedColor())
            self.button("xmark", "关闭", "quit:", w - 40, 60)
            self.history_btn = self.button(
                "clock.arrow.circlepath", "历史任务", "history:", w - 130, 60
            )
            self.decline_btn = self.button("xmark.circle", "拒绝", "decline:", w - 160, 60)
            self.approve_btn = self.button(
                "checkmark.circle", "允许这一次", "approve:", w - 130, 60
            )
            self.approve_btn.setContentTintColor_(A.NSColor.systemTealColor())
            self.decline_btn.setHidden_(True)
            self.approve_btn.setHidden_(True)
        self.window.orderFrontRegardless()
        self.full = None

    @objc.python_method
    def shrink(self):
        if self.full is not None or self.prompting:
            return
        self.collapse()
        if self.minimal:
            keep = {self.pause_btn, self.stop_btn, self.quit_btn}
        else:
            keep = {self.status, self.pause_btn, self.stop_btn}
        # 语音模式把麦克风也留在小条里：文字发起的任务途中也能点开语音介入。
        if not self.mic.isHidden():
            keep.add(self.mic)
        views = list(self.view.subviews())
        self.full = (
            self.window.frame(),
            [(v, v.frame(), v.isHidden()) for v in views],
        )
        for v in views:
            if v not in keep:
                v.setHidden_(True)
        if self.minimal:
            order = [
                b for b in (self.mic, self.pause_btn, self.stop_btn, self.quit_btn) if b in keep
            ]
            for b in order:
                b.setHidden_(False)
            w, h = 24 + 28 * len(order) + 2 * (len(order) - 1), PILL[1]
            self.view.layer().setCornerRadius_(h / 2)
            x = w - 12 - 28
            for b in reversed(order):
                b.setFrame_(((x, (h - 28) / 2), (28, 28)))
                x -= 30
        else:
            w, h = PILL if self.mic in keep else (PILL[0] - 40, PILL[1])
            self.view.layer().setCornerRadius_(h / 2)
            self.status.setFrame_(((16, 10), (w - (124 if self.mic in keep else 94), 20)))
            if self.mic in keep:
                self.mic.setFrame_(((w - 100, 6), (28, 28)))
            self.pause_btn.setFrame_(((w - 70, 6), (28, 28)))
            self.stop_btn.setFrame_(((w - 40, 6), (28, 28)))
        self.place(w, h)

    @objc.python_method
    def center_of(self):
        frame = self.window.frame()
        return (
            frame.origin.x + frame.size.width / 2,
            frame.origin.y + frame.size.height / 2,
        )

    @objc.python_method
    def place(self, width, height, center=None):
        """按中心点摆窗口：用当前中心（默认底部居中；拖过就在拖到的位置），大小变化不跑偏。"""
        cx, cy = center if center is not None else self.center_of()
        origin = (cx - width / 2, cy - height / 2)
        self.window.setFrame_display_((origin, (width, height)), True)

    def windowDidMove_(self, notification):
        """拖动窗口后记下中心位置，之后收起/展开都按它摆。"""
        if self.window is not None:
            save_center(self.center_of())

    @objc.python_method
    def grow(self):
        if self.full is None:
            return
        frame, views = self.full
        self.full = None
        for view, spot, hidden in views:
            view.setFrame_(spot)
            view.setHidden_(hidden)
        self.view.layer().setCornerRadius_(RADIUS)
        self.place(frame.size.width, frame.size.height)

    @objc.python_method
    def button(self, icon, title, action, x, y, size=16, box=28):
        symbol = A.NSImage.imageWithSystemSymbolName_accessibilityDescription_(icon, title)
        btn = A.NSButton.buttonWithImage_target_action_(symbol, self, action)
        btn.setBordered_(False)
        btn.setToolTip_(title)
        btn.setFrame_(((x, y), (box, box)))
        btn.setImageScaling_(A.NSImageScaleProportionallyDown)
        btn.setImagePosition_(A.NSImageOnly)
        btn.setAlignment_(A.NSTextAlignmentCenter)
        symbol = symbol.imageWithSymbolConfiguration_(
            A.NSImageSymbolConfiguration.configurationWithPointSize_weight_(
                size, A.NSFontWeightMedium
            )
        )
        btn.setImage_(symbol)
        self.view.addSubview_(btn)
        return btn

    @objc.python_method
    def contains(self, p):
        height = Q.CGDisplayBounds(Q.CGMainDisplayID()).size.height
        return A.NSPointInRect((p[0], height - p[1]), self.window.frame())

    @objc.python_method
    def update(self, value):
        self.status.setStringValue_(value)
        self.status.setToolTip_(value)

    @objc.python_method
    def hint(self, value):
        """浮窗上的提示。完整版写在状态行，精简版没有状态行，用顶部小卡片显示。"""
        self.update(value)
        if self.minimal:
            self.summary.show(value, "LightSkyDive · 提示")

    @objc.python_method
    def bind(self, client):
        if client is None:
            self.grow()
        self.client = client
        self.input_active = False
        self.pause_btn.setEnabled_(False)
        self.stop_btn.setEnabled_(False)
        self.field.setEnabled_(client is not None)
        self.field.setPlaceholderString_("输入桌面任务")
        self.submit_btn.setEnabled_(client is not None)
        if client:
            self.update(self.last or "就绪")

    @objc.python_method
    def notify(self, event):
        if event["type"] in ("input.accepted", "status", "frame.stats", "action"):
            # 开始下一步了：收起回答卡片，别挡住画面。
            self.summary.hide()
        if event["type"] == "input.accepted":
            self.timing.setStringValue_("")
        if event["type"] in ("input.paused", "input.accepted"):
            paused = event.get("active") is True
            # 暂停时要能补充指令，展开；继续执行时再缩回去。
            if paused:
                self.grow()
            else:
                self.shrink()
            label = "继续执行" if paused else "暂停接管"
            icon = "play.circle" if paused else "pause.circle"
            self.pause_btn.setImage_(
                A.NSImage.imageWithSystemSymbolName_accessibilityDescription_(icon, label)
            )
            self.pause_btn.setToolTip_(label)
            self.pause_btn.setEnabled_(True)
            self.stop_btn.setEnabled_(True)
            self.field.setPlaceholderString_("补充或修改任务")
            self.update("已暂停 · 可接管" if paused else "正在采集画面")
            if event.get("reason") == "loop":
                self.update("重复操作已暂停 · 可补充指令或继续")
            elif event.get("reason") == "partial_text":
                self.update("输入中断 · 请核对已输入的文字再继续")
            elif event.get("reason") == "invalid_tool":
                self.update("几次都没给出可执行的操作 · 已暂停，可补充指令或继续")
            elif event.get("reason") == "model_timeout":
                stage = "未收到模型输出" if event["stage"] == "first_output" else "生成中断"
                self.update(f"{stage} · 已暂停，可继续")
        elif event["type"] == "action" and event.get("live"):
            self.update("正在输入文字")
        elif event["type"] == "action" and event.get("op") == "ready":
            self.update("正在执行")
        elif event["type"] == "status":
            message = event["message"]
            self.update("模型正在决策" if message == "正在观察" else message)
            if event.get("partial") is False and self.voice:
                self.voice.set()
        elif event["type"] == "voice.audio" and event.get("data"):
            import base64

            if self.speaker is None:
                from .speech import Speaker

                self.speaker = Speaker()
            self.speaker.play(base64.b64decode(event["data"]), event.get("rate", 24000))
        elif event["type"] == "voice.error":
            self.hint(event.get("message") or "语音服务不可用")
            if self.voice:
                self.voice.set()
        elif event["type"] == "review":
            self.update("正在复核" if event["stage"] == "begin" else "已复核")
        elif event["type"] == "frame.stats":
            detail = event.get("failure") or f"{event['step_ms'] / 1000:.2f} 秒"
            self.update(f"第 {event['index']} 步  ·  {detail}")
            if "total" in event:
                self.timing.setStringValue_(timing_line(event["total"]))
        elif event["type"] == "task.end":
            answer = event.get("answer") or ""
            reason = event.get("reason", "answered")
            self.ended(reason, answer)
            self.last = outcome(reason)
            self.update(self.last)

    @objc.python_method
    def spawn(self, work):
        job = asyncio.create_task(work)
        self.ongoing.add(job)
        job.add_done_callback(self.finished)

    @objc.python_method
    def finished(self, task):
        self.ongoing.discard(task)
        if not task.cancelled() and (error := task.exception()):
            self.update(f"操作失败 · {type(error).__name__}")

    def controlTextDidBeginEditing_(self, notification):
        if self.client and not self.input_active:
            self.input_active = True
            self.spawn(self.client.compose(True))

    def controlTextDidEndEditing_(self, notification):
        if self.client and self.input_active:
            self.input_active = False
            self.spawn(self.client.compose(False))

    def history_(self, sender):
        if self.full is not None:
            return
        if self.rows:
            self.collapse()
        else:
            self.expand()

    @objc.python_method
    def expand(self):
        entries = self.recent.latest(SHOWN)
        width = self.view.frame().size.width
        items = [(label(e), e["answer"] or e["text"], "pick:") for e in entries]
        items.append(
            ("清空历史", "删除本机保存的任务历史", "clear:") if entries else ("暂无历史", "", None)
        )
        for index, (title, tip, action) in enumerate(items):
            row = A.NSButton.buttonWithTitle_target_action_(title, self, action)
            row.setBordered_(False)
            row.setAlignment_(A.NSTextAlignmentLeft)
            row.setFont_(A.NSFont.systemFontOfSize_(12))
            row.cell().setLineBreakMode_(A.NSLineBreakByTruncatingTail)
            row.setToolTip_(tip)
            row.setTag_(index)
            row.setEnabled_(action is not None)
            if action == "clear:":
                row.setContentTintColor_(A.NSColor.systemRedColor())
            # 最新的一条紧挨着上面那排按钮，越往上越早。
            row.setFrame_(((18, self.base_height - 4 + index * ROW), (width - 36, ROW)))
            self.view.addSubview_(row)
            self.rows.append(row)
        self.resize(self.base_height + len(items) * ROW + 4)

    @objc.python_method
    def collapse(self):
        for row in self.rows:
            row.removeFromSuperview()
        self.rows = []
        self.resize(self.base_height)

    @objc.python_method
    def resize(self, height):
        frame = self.window.frame()
        self.window.setFrame_display_((frame.origin, (frame.size.width, height)), True)

    def pick_(self, sender):
        entries = self.recent.latest(SHOWN)
        if sender.tag() < len(entries):
            # 只填回输入框，改完再提交，不会直接执行。
            self.field.setStringValue_(entries[sender.tag()]["text"])
            self.window.makeKeyWindow()
            self.window.makeFirstResponder_(self.field)
        self.collapse()

    def clear_(self, sender):
        self.recent.clear()
        self.collapse()

    @objc.python_method
    def ended(self, reason, answer=""):
        self.grow()
        self.recent.finish(reason, answer)
        if reason == "answered" and answer.strip():
            self.summary.show(answer)
        if self.rows:
            self.collapse()
            self.expand()

    def submit_(self, sender):
        task = self.field.stringValue().strip()
        if not self.client or not task:
            return
        if len(task.encode()) > 8192:
            self.update("指令不能超过 8 KiB")
            return
        self.recent.add(task)
        self.collapse()
        self.field.setStringValue_("")
        self.input_active = False
        self.window.makeFirstResponder_(None)
        self.window.resignKeyWindow()
        self.update("正在提交")
        self.spawn(self.client.submit(task))

    def speak_(self, sender):
        if not self.client:
            return
        if not self.client.voice:
            self.hint("网关未配置语音服务")
            return
        if self.voice:
            self.voice.set()
            return
        self.voice = asyncio.Event()
        self.spawn(self.record())

    @objc.python_method
    async def record(self):
        from .speech import microphone

        self.update("正在听")
        self.mic.setContentTintColor_(A.NSColor.systemRedColor())
        try:
            await microphone(self.client, self.voice)
        finally:
            self.voice = None
            self.mic.setContentTintColor_(A.NSColor.controlTextColor())

    def stop_(self, sender):
        if self.voice:
            self.voice.set()
        if self.client:
            self.spawn(self.client.stop())
        self.update("已停止")

    def pause_(self, sender):
        if self.client and not self.client.ctrl.stopped:
            self.window.resignKeyWindow()
            self.spawn(self.client.pause(not self.client.paused))

    def quit_(self, sender):
        self.stop_(sender)
        self.closing.set()

    def decline_(self, sender):
        if self.pending and not self.pending.done():
            self.pending.set_result(False)

    def approve_(self, sender):
        if self.pending and not self.pending.done():
            self.pending.set_result(True)

    @objc.python_method
    def prompt(self):
        """精简版平时没有状态行：要人确认时临时把窗口加高一行放提示和两个按钮。"""
        frame = self.window.frame()
        self.prompt_frame = frame
        self.prompting = True
        w = frame.size.width
        origin = frame.origin
        self.window.setFrame_display_(((origin.x, origin.y), (w, HEIGHT)), True)
        self.status.setHidden_(False)
        self.status.setFrame_(((14, 64), (w - 14 - 76, 20)))
        self.decline_btn.setHidden_(False)
        self.approve_btn.setHidden_(False)
        self.decline_btn.setFrame_(((w - 70, 60), (28, 28)))
        self.approve_btn.setFrame_(((w - 40, 60), (28, 28)))

    @objc.python_method
    def unprompt(self):
        self.prompting = False
        self.status.setHidden_(True)
        self.decline_btn.setHidden_(True)
        self.approve_btn.setHidden_(True)
        self.window.setFrame_display_(self.prompt_frame, True)

    @objc.python_method
    async def confirm(self, name, args, app):
        if self.pending:
            return False
        self.pending = asyncio.get_running_loop().create_future()
        shrunk = self.full is not None
        self.grow()
        if self.minimal:
            self.prompt()
        else:
            frame = self.status.frame()
            self.status.setFrameSize_((frame.size.width - 80, frame.size.height))
        label = args.get("element") or " + ".join(args.get("keys", ())) or "输入文字"
        reason = args.get("reason", "")
        self.update(f"确认{reason} · {app or '未知应用'} · {label}")
        self.status.setToolTip_(json.dumps(args, ensure_ascii=False))
        # 确认按钮占了历史按钮的位置。
        self.history_btn.setHidden_(True)
        self.decline_btn.setHidden_(False)
        self.approve_btn.setHidden_(False)
        try:
            if reason != "删除":
                # 付款这类还要等人明确点「允许这一次」。
                return await self.pending
            deadline = time.monotonic() + PACED
            while not self.pending.done():
                left = deadline - time.monotonic()
                if left <= 0:
                    return True
                self.update(f"{math.ceil(left)} 秒后{reason} · {app or '未知应用'} · {label}")
                await asyncio.wait((self.pending,), timeout=min(0.2, left))
            return self.pending.result()
        finally:
            self.pending = None
            self.decline_btn.setHidden_(True)
            self.approve_btn.setHidden_(True)
            if self.minimal:
                self.unprompt()
            else:
                self.history_btn.setHidden_(False)
                self.status.setFrame_(frame)
            self.window.resignKeyWindow()
            if shrunk:
                self.shrink()

    @objc.python_method
    async def cleanup(self):
        for task in list(self.ongoing):
            task.cancel()
        await asyncio.gather(*self.ongoing, return_exceptions=True)
        self.window.orderOut_(None)
