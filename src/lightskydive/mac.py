import asyncio
import os
import time

import objc
import Quartz as Q
from Foundation import NSString

from .mac_capture import Capture, window_stack

MARKER = 0x534B5944
# type_text 里的 Tab 和回车之后等这么久再打后面的字。
NAVIGATE = 0.06
KEYS = dict(zip("asdfhgzxcv", range(10), strict=True))
KEYS.update(dict(zip("bqwerty123465=97-80]ou[ip", range(11, 36), strict=True)))
KEYS.update(
    {
        "enter": 36,
        "l": 37,
        "j": 38,
        "'": 39,
        "k": 40,
        ";": 41,
        "\\": 42,
        ",": 43,
        "/": 44,
        "n": 45,
        "m": 46,
        ".": 47,
        "tab": 48,
        "space": 49,
        "`": 50,
        "backspace": 51,
        "escape": 53,
        "meta": 55,
        "shift": 56,
        "alt": 58,
        "ctrl": 59,
        "home": 115,
        "pageup": 116,
        "delete": 117,
        "end": 119,
        "pagedown": 121,
        "left": 123,
        "right": 124,
        "down": 125,
        "up": 126,
    }
)
KEYS.update(
    {f"f{i}": k for i, k in enumerate([122, 120, 99, 118, 96, 97, 98, 100, 101, 109, 103, 111], 1)}
)
MODS = {
    "shift": Q.kCGEventFlagMaskShift,
    "meta": Q.kCGEventFlagMaskCommand,
    "ctrl": Q.kCGEventFlagMaskControl,
    "alt": Q.kCGEventFlagMaskAlternate,
}
BUTTONS = {"left": (0, 1, 2), "right": (1, 3, 4), "middle": (2, 25, 26)}


class MacDesktop(Capture):
    @property
    def capabilities(self):
        if self.test_window:
            # 测试窗只采集、只操作本进程的这一个窗口，不含桌面上的其它内容。
            return ("macos.fixture", "isolated", "elements")
        return ("macos", "frame.detail", "text.live", "elements", "app.open")

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.tree = None
        # 各应用第一次被问到控件的时间。
        self.primed = {}
        # 网页里各分支的前后关系，在多次读取之间保留。
        self.stacking = {}
        self.held = []
        self.button = None
        self.flags = 0
        self.source = Q.CGEventSourceCreate(Q.kCGEventSourceStatePrivate)
        self.last_esc = 0
        self.tap = None
        self.client = None
        self.contains = None
        self.home = None if self.test_window else os.path.expanduser("~")
        self.apps = None
        if not self.test_window:
            from .mac_apps import Apps

            self.apps = Apps()
            self.apps.warm()

    def post(self, event):
        Q.CGEventSetIntegerValueField(event, Q.kCGEventSourceUserData, MARKER)
        Q.CGEventSetFlags(event, self.flags)
        if self.test_window:
            Q.CGEventPostToPid(os.getpid(), event)
        else:
            Q.CGEventPost(Q.kCGHIDEventTap, event)

    def key(self, key, down):
        if down:
            self.held.append(key)
            self.flags |= MODS.get(key, 0)
        else:
            self.flags &= ~MODS.get(key, 0)
        self.post(Q.CGEventCreateKeyboardEvent(self.source, KEYS[key], down))

    def mouse(self, kind, point, button=0, count=1):
        event = Q.CGEventCreateMouseEvent(self.source, kind, point, button)
        Q.CGEventSetIntegerValueField(event, Q.kCGMouseEventClickState, count)
        self.post(event)

    def release_all(self):
        while self.held:
            self.key(self.held.pop(), False)
        if self.button:
            up, point, button, count = self.button
            self.mouse(up, point, button, count)
            self.button = None

    async def release(self):
        self.release_all()

    def point(self, args, prefix=""):
        p = (self.origin[0] + args[prefix + "x"], self.origin[1] + args[prefix + "y"])
        if self.contains and self.contains(p):
            raise ValueError("不能操作助手窗口")
        return p

    async def type_text(self, value):
        target = self.focus_pid
        text = NSString.stringWithString_(value)
        index = 0
        typed = 0
        while index < text.length():
            if not target or self.foreground_pid() != target:
                raise RuntimeError("输入目标应用已切换")
            if self.secure():
                raise RuntimeError("请自行完成安全输入")
            if self.client:
                ctrl = self.client.ctrl
                if ctrl.stopped or not ctrl.accepting or ctrl.composing:
                    raise RuntimeError("已停止输入")
            # 一次键盘事件只带一个组合字符，和真的逐字敲一样。有的控件按单次按键处理，
            # 一次塞进多个字符时只认第一个，所以不能打包发。每 16 个字符让出一次事件循环。
            span = text.rangeOfComposedCharacterSequenceAtIndex_(index)
            part = text.substringWithRange_(span)
            if part in ("\t", "\n"):
                # 换行和制表符按真的回车键、Tab 键发。作为字符打进去时，Excel 在格子里另起一行，
                # 表格和表单都跳不到下一格。前后都等一下：应用要先接住前面的字，再换到下一格。
                await asyncio.sleep(NAVIGATE)
                key = "tab" if part == "\t" else "enter"
                self.key(key, True)
                self.key(key, False)
                self.held.remove(key)
                await asyncio.sleep(NAVIGATE)
            else:
                for down in (True, False):
                    event = Q.CGEventCreateKeyboardEvent(self.source, 0, down)
                    Q.CGEventKeyboardSetUnicodeString(event, span.length, part)
                    self.post(event)
            index += span.length
            typed += 1
            if typed >= 16:
                typed = 0
                await asyncio.sleep(0.004)
            else:
                await asyncio.sleep(0)

    async def perform(self, name, args):
        if name == "switch_display":
            await self.refresh(args["display"])
            return
        if name == "open_app":
            return await self.open_app(args["name"])
        if "x" in args:
            point = self.point(args)
            self.mouse(Q.kCGEventMouseMoved, point)
        try:
            if name == "click":
                button, down, up = BUTTONS[args["button"]]
                for count in range(1, args["count"] + 1):
                    self.button = (up, point, button, count)
                    self.mouse(down, point, button, count)
                    await asyncio.sleep(0.022)
                    self.release_all()
                    await asyncio.sleep(0.025)
            elif name == "drag":
                destination = self.point(args, "end_")
                self.button = (Q.kCGEventLeftMouseUp, point, 0, 1)
                self.mouse(Q.kCGEventLeftMouseDown, point)
                for i in range(1, 16):
                    pos = tuple(
                        a + (b - a) * i / 15 for a, b in zip(point, destination, strict=True)
                    )
                    self.button = (Q.kCGEventLeftMouseUp, pos, 0, 1)
                    self.mouse(Q.kCGEventLeftMouseDragged, pos)
                    await asyncio.sleep(0.012)
            elif name == "scroll":
                self.post(
                    Q.CGEventCreateScrollWheelEvent(
                        self.source, Q.kCGScrollEventUnitPixel, 2, -args["dy"], -args["dx"]
                    )
                )
            elif name == "press":
                for k in args["keys"]:
                    self.key(k, True)
            elif name == "type_text":
                await self.type_text(args["text"])
            elif name not in {"move", "release"}:
                raise ValueError("未知动作")
        finally:
            self.release_all()

    async def open_app(self, name):
        from .mac_apps import launch

        if self.apps is None:
            raise ValueError("测试窗不能打开应用")
        path = await asyncio.to_thread(self.apps.find, name)
        if path is None:
            return "failed: app not found, use Spotlight"
        await launch(path)

    def accessibility(self):
        if self.tree is None:
            from .mac_elements import Accessibility

            self.tree = Accessibility()
        return self.tree

    def focus_label(self):
        """键盘焦点所在控件的一句话名称，例如 combobox "名称框"。读不到时为空。"""
        if self.test_window:
            return ""
        pid = self.foreground_pid()
        if not pid:
            return ""
        from .mac_elements import focus_label

        with objc.autorelease_pool():
            tree = self.accessibility()
            return focus_label(tree, tree.get(tree.application(pid), "AXFocusedUIElement"))

    async def elements(self):
        """前台应用当前可见的控件，坐标与采集的画面一致。前台是助手自己时不读。"""
        pid = os.getpid() if self.test_window else self.focus_pid
        if not pid or (pid == os.getpid() and not self.test_window):
            return None
        # 查询由对方应用的主线程应答，放在工作线程里等，不占用事件循环。
        return await asyncio.to_thread(
            self.read_elements, self.accessibility(), pid, self.origin, self.size
        )

    def read_elements(self, tree, pid, origin, size):
        from .mac_elements import read

        with objc.autorelease_pool():
            stack, menubar = window_stack((*origin, *size))
            if self.test_window:
                # 测试窗按窗口采集，不受别的应用遮挡，只留它自己的窗口用来找菜单和弹出框。
                stack = [entry for entry in stack if entry[0] == pid]
                return read(tree, pid, origin, size, stack, window=(*origin, *size))
            if pid not in self.primed:
                self.prime(tree, pid)
            # 浏览器的网页控件树在第一次被问到之后才开始构建，稍等它一下。
            wait = self.primed[pid] + 0.15 - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            if len(self.stacking) > 4096:
                self.stacking.clear()
            return read(
                tree,
                pid,
                origin,
                size,
                stack,
                skip=os.getpid(),
                menubar=menubar,
                memory=self.stacking,
            )

    def prime(self, tree, pid):
        with objc.autorelease_pool():
            tree.get(tree.application(pid), "AXRole")
        self.primed.setdefault(pid, time.monotonic())

    async def prepare(self):
        """任务开始前先问一次前台应用，等到第一次读控件时浏览器已经把网页部分准备好。"""
        pid = 0 if self.test_window else self.foreground_pid()
        if pid and pid != os.getpid() and pid not in self.primed:
            await asyncio.to_thread(self.prime, self.accessibility(), pid)

    def monitor(self, client):
        self.client = client
        self.last_esc = 0
        kinds = (
            Q.kCGEventMouseMoved,
            Q.kCGEventKeyDown,
            Q.kCGEventFlagsChanged,
            Q.kCGEventScrollWheel,
            Q.kCGEventLeftMouseDown,
            Q.kCGEventRightMouseDown,
            Q.kCGEventOtherMouseDown,
            Q.kCGEventLeftMouseDragged,
            Q.kCGEventRightMouseDragged,
            Q.kCGEventOtherMouseDragged,
        )
        self.tap = Q.CGEventTapCreate(
            Q.kCGSessionEventTap,
            Q.kCGHeadInsertEventTap,
            Q.kCGEventTapOptionListenOnly,
            sum(1 << k for k in kinds),
            self.listen,
            None,
        )
        if not self.tap:
            raise RuntimeError("无法监听输入")
        self.runloop = Q.CFMachPortCreateRunLoopSource(None, self.tap, 0)
        Q.CFRunLoopAddSource(Q.CFRunLoopGetCurrent(), self.runloop, Q.kCFRunLoopCommonModes)
        Q.CGEventTapEnable(self.tap, True)

    def listen(self, proxy, kind, event, context):
        client = self.client
        if not client or client.ctrl.stopped:
            return event
        if kind in (Q.kCGEventTapDisabledByTimeout, Q.kCGEventTapDisabledByUserInput):
            self.release_all()
            asyncio.create_task(client.stop())
            return event
        if Q.CGEventGetIntegerValueField(event, Q.kCGEventSourceUserData) == MARKER:
            return event
        now = time.monotonic()
        if (
            kind == Q.kCGEventKeyDown
            and Q.CGEventGetIntegerValueField(event, Q.kCGKeyboardEventKeycode) == 53
        ):
            if not Q.CGEventGetIntegerValueField(event, Q.kCGKeyboardEventAutorepeat):
                if now - self.last_esc < 0.5:
                    self.release_all()
                    client.ctrl.stopped = True
                    asyncio.create_task(client.stop())
                    return event
                self.last_esc = now
        if (
            self.contains
            and self.contains(Q.CGEventGetLocation(event))
            and kind not in (Q.kCGEventKeyDown, Q.kCGEventFlagsChanged)
        ):
            return event
        if client.ctrl.composing or not client.ctrl.accepting:
            return event
        category = (
            "keyboard"
            if kind in (Q.kCGEventKeyDown, Q.kCGEventFlagsChanged)
            else ("motion" if kind == Q.kCGEventMouseMoved else "pointer")
        )
        self.release_all()
        asyncio.create_task(client.preempt(category))
        return event

    def close(self):
        self.release_all()
        if self.tap:
            Q.CGEventTapEnable(self.tap, False)
            Q.CFRunLoopRemoveSource(Q.CFRunLoopGetCurrent(), self.runloop, Q.kCFRunLoopCommonModes)
            self.tap = None
        self.client = None
