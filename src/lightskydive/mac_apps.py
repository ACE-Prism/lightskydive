"""按名称在本机找应用并打开，供 open_app 使用。

名称可以是英文名、系统语言下的显示名（如“计算器”）或 .app 文件名，大小写、空格和结尾的
app、应用 都不计。找不到或有多个同样像的候选时不打开，交回模型改用 Spotlight。
"""

import asyncio
import os
import re
import subprocess
import threading
import time
import unicodedata

import AppKit as A
import Quartz as Q

FOLDERS = (
    "/Applications",
    "/Applications/Utilities",
    "/System/Applications",
    "/System/Applications/Utilities",
    "/System/Library/CoreServices",
    os.path.expanduser("~/Applications"),
)
# CoreServices 下多是系统内部组件，只收这几个用户会说出名字的。
CORE = {"Finder.app"}


def normal(name):
    name = unicodedata.normalize("NFKC", name).casefold().strip()
    name = re.sub(r"\.app$", "", name)
    name = re.sub(r"(\s+app|应用程序|应用|app)$", "", name) or name
    return re.sub(r"[\s\-_·.]+", "", name)


def names(path):
    found = {os.path.basename(path)[:-4]}
    found.add(A.NSFileManager.defaultManager().displayNameAtPath_(path))
    bundle = A.NSBundle.bundleWithPath_(path)
    if bundle is not None:
        for info in (bundle.infoDictionary(), bundle.localizedInfoDictionary()):
            for key in ("CFBundleDisplayName", "CFBundleName"):
                if info and info.get(key):
                    found.add(str(info[key]))
        # 系统应用的中文名多半只在 InfoPlist.strings 里。
        for lang in ("zh_CN", "zh-Hans", "zh_TW", "zh-Hant", "en", "Base"):
            table = bundle.pathForResource_ofType_inDirectory_forLocalization_(
                "InfoPlist", "strings", None, lang
            ) or bundle.pathForResource_ofType_inDirectory_forLocalization_(
                "InfoPlist", "loctable", None, lang
            )
            if not table:
                continue
            data = A.NSDictionary.dictionaryWithContentsOfFile_(table)
            if data is None:
                continue
            # loctable 是按语言分组的字典，strings 直接就是键值。
            groups = data.values() if table.endswith(".loctable") else [data]
            for group in groups:
                if not hasattr(group, "get"):
                    continue
                for key in ("CFBundleDisplayName", "CFBundleName"):
                    if group.get(key):
                        found.add(str(group[key]))
    return {n for n in found if n}


def index():
    apps = {}
    for folder in FOLDERS:
        try:
            entries = os.listdir(folder)
        except OSError:
            continue
        for entry in entries:
            if not entry.endswith(".app"):
                continue
            if folder.endswith("CoreServices") and entry not in CORE:
                continue
            path = os.path.join(folder, entry)
            apps.setdefault(os.path.realpath(path), names(path))
    return apps


class Apps:
    def __init__(self):
        self.apps = None
        self.built = 0.0
        self.lock = threading.Lock()

    def warm(self):
        threading.Thread(target=self.table, daemon=True).start()

    def table(self):
        # 新装的应用十分钟内也能找到。
        with self.lock:
            if self.apps is None or time.monotonic() - self.built > 600:
                self.apps, self.built = index(), time.monotonic()
            return self.apps

    def find(self, name):
        wanted = normal(name)
        if not wanted:
            return None
        exact, prefix = [], []
        for path, labels in self.table().items():
            keys = {normal(label) for label in labels}
            if wanted in keys:
                exact.append(path)
            elif len(wanted) >= 2 and any(key.startswith(wanted) for key in keys):
                prefix.append(path)
        for group in (exact, prefix):
            if len(group) == 1:
                return group[0]
            if group:
                # 同名时系统自带的优先，其余视为说不清。
                system = [p for p in group if p.startswith("/System/")]
                return system[0] if len(system) == 1 else None
        return None


def windows(pid):
    """这个进程此刻在屏幕上的普通窗口的位置和大小。"""
    rows = Q.CGWindowListCopyWindowInfo(
        Q.kCGWindowListOptionOnScreenOnly | Q.kCGWindowListExcludeDesktopElements,
        Q.kCGNullWindowID,
    )
    found = []
    for row in rows or []:
        bounds = row[Q.kCGWindowBounds]
        if (
            row[Q.kCGWindowOwnerPID] == pid
            and row[Q.kCGWindowLayer] == 0
            and bounds["Width"] >= 100
            and bounds["Height"] >= 80
            and row.get(Q.kCGWindowAlpha, 1) > 0.9
        ):
            found.append((bounds["X"], bounds["Y"], bounds["Width"], bounds["Height"]))
    return sorted(found)


async def settle(pid, limit=1.5):
    """等应用的窗口出现、连续两次取到的位置大小不变，最多 limit 秒。

    刚启动的应用要过一会儿才弹出窗口，还有放大的动画。动作回执早于窗口出现时，下一张截图
    拍到的是半截画面，模型据此出的动作多半要作废重来。没有窗口的应用等满 limit 后照常返回。
    """
    deadline = time.monotonic() + limit
    last = None
    while time.monotonic() < deadline:
        now = windows(pid)
        if now and now == last:
            return
        last = now
        await asyncio.sleep(0.08)


async def launch(path):
    """打开应用并等它到前台、窗口稳定下来，返回它的显示名。

    用系统的 open 命令：后台进程里 NSWorkspace 的激活请求在 macOS 14 以后常被忽略，
    应用起来了却一直在后台；open 走启动服务，应用已经开着时会把它叫到前台。
    """
    result = await asyncio.to_thread(
        subprocess.run, ["open", "-a", path], timeout=5, capture_output=True
    )
    if result.returncode != 0:
        message = result.stderr.decode(errors="replace").strip()
        raise RuntimeError(message or "无法打开应用")
    bundle = A.NSBundle.bundleWithPath_(path)
    ident = bundle.bundleIdentifier() if bundle is not None else None
    async with asyncio.timeout(4):
        while True:
            running = (
                A.NSRunningApplication.runningApplicationsWithBundleIdentifier_(ident)
                if ident
                else []
            )
            active = next((app for app in running if app.isActive()), None)
            front = A.NSWorkspace.sharedWorkspace().frontmostApplication()
            if active is None and front is not None and front.bundleIdentifier() == ident:
                active = front
            if active is not None:
                break
            for app in running:
                app.unhide()
                app.activateWithOptions_(A.NSApplicationActivateIgnoringOtherApps)
            await asyncio.sleep(0.1)
    await settle(active.processIdentifier())
    return active.localizedName()
