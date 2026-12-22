"""通过系统辅助功能接口读取 macOS 应用里可见的可交互控件。

读的范围是前台应用的当前窗口、它的菜单栏、浮在窗口上面的菜单、弹出框和对话框，以及键盘
焦点所在的其它进程的窗口，例如聚焦搜索。结果只含应用自己公开、并且在画面上没被别的窗口
挡住的控件，坐标以所读显示器的左上角为原点。

打开的菜单和弹出框在控件树上挂的位置各不相同，弹出按钮的菜单在按钮下面，弹出框在它指向
的控件下面。它们在屏幕上各占一个小窗口，这里从窗口列表找到它们，再问应用那个位置上是谁。

各应用回答一次查询要 0.1 到几毫秒，整棵树可能有上千个节点。原生界面按层遍历，滚出可视区域
的子树不进去，表格只看可见的行。网页排在最后按文档顺序读，长列表先用二分找出可见的一段。
全程有节点数和时间上限，超限时保住已经读到的部分，标记为不完整。

浏览器和 Electron 应用平时不公开网页里的控件，辅助工具查询应用的角色之后才开始构建，这里
每次读取都先查一次。这是系统约定的做法，不改动应用的任何设置。

网页里的吸顶栏、弹层会盖住别的控件，被盖住的仍然在控件树上，位置也照常上报。两个分支的
范围重叠时，用应用自己的命中测试问一次谁在上面，结果记下来供同一对分支的其它控件使用。
"""

import re
import time
from collections import deque
from typing import NamedTuple

import numpy as np

from .elements import LIMIT, TEXT

BUDGET = 0.45
NODES = 3000
# 一次取回的子节点上限。取回的只是引用，逐个查询才费时间。
FETCH = 20000
# 排列没有规律、只能逐个查询时，一个容器最多看这么多个子节点。
CHILDREN = 600
TIMEOUT = 0.3
# 子节点超过这个数的容器先找出可见的一段，不逐个查询。
LONG = 48
# 网页里不在可视范围内的容器最多进去看这么多个。
HIDDEN = 120
# 截断时留给菜单栏的名额。
BAR = 16
# 一次读取最多做几次命中测试，每次要等网页算出结果，十几毫秒。
TESTS = 6
# 分出的前后关系保留多久。页面换了以后节点编号可能重用，不能一直信。
REMEMBER = 15.0
ROLES = {
    "AXButton": "button",
    "AXMenuButton": "button",
    "AXDisclosureTriangle": "button",
    "AXColorWell": "button",
    "AXLink": "link",
    "AXCheckBox": "checkbox",
    "AXRadioButton": "radio",
    "AXSwitch": "switch",
    "AXPopUpButton": "combobox",
    "AXComboBox": "combobox",
    "AXTextField": "textbox",
    "AXTextArea": "textbox",
    "AXMenuItem": "menuitem",
    "AXMenuBarItem": "menuitem",
    "AXSlider": "slider",
    "AXIncrementor": "spinbutton",
    "AXRow": "row",
    "AXTab": "tab",
}
SUBROLES = {
    "AXSearchField": "searchbox",
    "AXSecureTextField": "textbox",
    "AXTabButton": "tab",
    "AXSwitch": "switch",
    "AXToggle": "switch",
}
# 这些控件没有文字，用固定的名字。
FIXED = {
    "AXCloseButton": "close window",
    "AXMinimizeButton": "minimize window",
    "AXZoomButton": "zoom window",
    "AXFullScreenButton": "full screen",
    "AXDisclosureTriangle": "disclosure triangle",
}
# 弹出菜单所在的窗口层级。
MENU_LEVEL = 101
# 这些容器只显示自己范围内的内容，子控件超出的部分看不见。
VIEWPORT = {"AXWindow", "AXSheet", "AXScrollArea", "AXWebArea", "AXMenu", "AXPopover", "AXDrawer"}
LAYERS = {"AXSheet": "sheet", "AXPopover": "popover", "AXMenu": "menu"}
# 菜单和附在窗口上的对话框打开时，窗口里别处点不到。
EXCLUSIVE = ("menu", "sheet")
# 不含可操作的子控件，不必进去。
OPAQUE = {
    "AXStaticText",
    "AXImage",
    "AXScrollBar",
    "AXValueIndicator",
    "AXSplitter",
    "AXGrowArea",
    "AXRuler",
    "AXProgressIndicator",
    "AXBusyIndicator",
    "AXRelevanceIndicator",
    "AXLevelIndicator",
    "AXListMarker",
}
# 键盘焦点在这些控件上可以直接打字。
TEXTUAL = {"AXTextField", "AXTextArea", "AXComboBox"}
# 焦点在这些控件上，打出的字进不了输入框。其余情况（列表、网页、画布、窗口本身）判断不了。
PASSIVE = {
    "AXButton",
    "AXMenuButton",
    "AXPopUpButton",
    "AXCheckBox",
    "AXRadioButton",
    "AXLink",
    "AXSlider",
    "AXDisclosureTriangle",
}
TOGGLES = {"checkbox", "radio", "switch"}
VALUED = {"textbox", "searchbox", "combobox", "slider", "spinbutton"}
ATTRS = (
    "AXRole",
    "AXSubrole",
    "AXTitle",
    "AXDescription",
    "AXEnabled",
    "AXFocused",
    "AXPosition",
    "AXSize",
    "AXSelected",
    "AXExpanded",
    "AXHelp",
    "AXPlaceholderValue",
    "AXVisibleRows",
    "AXVisibleChildren",
    "AXTitleUIElement",
    "AXMenuItemMarkChar",
)
PLACE = ("AXPosition", "AXSize")


class Accessibility:
    """对系统接口的薄封装，返回普通的 Python 值。测试里换成假的控件树。"""

    def __init__(self):
        import ApplicationServices as AX

        self.ax = AX
        self.system = AX.AXUIElementCreateSystemWide()
        # 在系统级对象上设置的超时对本进程发出的所有查询生效。应用没响应时尽快放弃。
        AX.AXUIElementSetMessagingTimeout(self.system, TIMEOUT)

    def application(self, pid):
        return self.ax.AXUIElementCreateApplication(pid)

    def plain(self, value):
        ax = self.ax
        if value is None or isinstance(value, bool | int | float):
            return value
        if isinstance(value, str):
            return str(value)
        if type(value).__name__ == "AXValueRef":
            kind = ax.AXValueGetType(value)
            if kind in (ax.kAXValueTypeCGPoint, ax.kAXValueTypeCGSize):
                done, data = ax.AXValueGetValue(value, kind, None)
                return tuple(data) if done else None
            # 读不到的属性以错误值占位。
            return None
        if hasattr(value, "objectAtIndex_"):
            return list(value)
        return value

    def get(self, node, name):
        error, value = self.ax.AXUIElementCopyAttributeValue(node, name, None)
        return None if error else self.plain(value)

    def batch(self, node, names):
        error, values = self.ax.AXUIElementCopyMultipleAttributeValues(node, names, 0, None)
        if error or values is None:
            return None
        return dict(zip(names, map(self.plain, values), strict=True))

    def children(self, node, limit=FETCH):
        error, values = self.ax.AXUIElementCopyAttributeValues(node, "AXChildren", 0, limit, None)
        return [] if error or values is None else list(values)

    def pid(self, node):
        error, pid = self.ax.AXUIElementGetPid(node, None)
        return None if error else pid

    def hit(self, app, x, y, *, web=False):
        """应用自己认为这一点上最靠前的控件。

        原生界面一次就准。浏览器第一次只按各元素的范围给个粗略结果，同时让网页去算准确的，
        几毫秒后再问才准，所以 web 为真时等到结果变了，或者等够时间。
        """
        error, first = self.ax.AXUIElementCopyElementAtPosition(app, x, y, None)
        node = first
        for _ in range(6 if web else 0):
            if error or node is None or node != first:
                break
            time.sleep(0.004)
            error, node = self.ax.AXUIElementCopyElementAtPosition(app, x, y, None)
        return None if error else node


def clean(value):
    return " ".join(value.split())[:TEXT] if isinstance(value, str) else ""


def frame(info):
    position, size = (info or {}).get("AXPosition"), (info or {}).get("AXSize")
    if not position or not size or len(position) != 2 or len(size) != 2:
        return None
    return (*position, *size)


def intersect(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    return (left, top, right - left, bottom - top) if right > left and bottom > top else None


def inside(point, box):
    return box[0] <= point[0] < box[0] + box[2] and box[1] <= point[1] < box[1] + box[3]


def centre(box):
    return box[0] + box[2] / 2, box[1] + box[3] / 2


def near(a, b):
    return all(abs(x - y) <= 2 for x, y in zip(a, b, strict=True))


def diverge(a, b):
    """两条从页面根往下的路径在第几层分开。一条是另一条的前缀时返回 None。"""
    for index, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return index
    return None


class Step(NamedTuple):
    node: object
    # 可视范围。
    clip: tuple | None = None
    # 等着起名的上层控件，或者包着它的那一行。
    owner: dict | None = None
    # 所在浮层。
    layer: str | None = None
    # 只为起名还能下探几层。
    naming: int = 0
    # 是否在网页里。
    web: bool = False
    # 不在可视范围内时是否仍然进去看。
    edge: bool = True
    # 网页里从页面根到上一层的节点。
    path: tuple = ()


def typable(info):
    """键盘焦点是否落在能打字的控件上。判断不了返回 None。"""
    role = info.get("AXRole") if info else None
    if role in TEXTUAL:
        return True
    return False if role in PASSIVE else None


def focus_label(tree, node):
    """键盘焦点所在控件的一句话名称，例如 combobox "名称框"。

    焦点控件自己没有名称时用外层控件的名称，例如 Excel 名称框里的输入框；一直找不到名称
    就只写控件类型，读不到焦点时为空。
    """
    kind = ""
    for _ in range(5):
        if node is None:
            break
        info = tree.batch(
            node, ("AXRole", "AXSubrole", "AXTitle", "AXDescription", "AXPlaceholderValue")
        )
        if not info:
            break
        kind = SUBROLES.get(info["AXSubrole"]) or ROLES.get(info["AXRole"]) or kind
        name = (
            clean(info["AXTitle"])
            or clean(info["AXDescription"])
            or clean(info["AXPlaceholderValue"])
        )
        if name:
            # 描述常带一长串上下文，只留开头："工作簿区域, osdtest, 工作表 1…"、"编辑栏. A,1"。
            name = re.split(r"[,，:：]", name)[0].split(". ")[0].strip()[:TEXT]
            if name:
                return f'{kind} "{name}"' if kind else name
        node = tree.get(node, "AXParent")
    return kind


class Reader:
    def __init__(self, tree, origin, size, stack, budget=BUDGET, memory=None):
        self.tree = tree
        # 网页里两个分支谁在上面，键是一对节点，值是前者是否在上和记下的时间。
        self.order = {} if memory is None else memory
        # 网页里读到的每个节点的路径和可见范围。
        self.records = []
        self.origin = origin
        self.display = (*origin, *size)
        # 从前到后的窗口，每项是进程号、范围和层级。空表示不知道叠放关系，不做遮挡判断。
        self.stack = stack
        # 已经作为浮层读过的节点，读窗口时再遇到就跳过。
        self.walked = set()
        self.deadline = time.monotonic() + budget
        self.count = 0
        self.hidden = 0
        self.truncated = False
        self.entries = []
        # 浮在窗口内容上面的原生菜单、弹出框和对话框的范围。
        self.covers = []

    def spent(self):
        if self.count >= NODES or time.monotonic() > self.deadline:
            self.truncated = True
        return self.truncated

    def entry(self, node, info, role, seen, layer, pid, bar, owner):
        subrole = info["AXSubrole"]
        kind = SUBROLES.get(subrole) or ROLES.get(role)
        seen = seen and intersect(seen, self.display)
        if not kind or not seen or min(seen[2:]) < 4:
            return None
        name = clean(info["AXTitle"]) or clean(info["AXDescription"])
        name = name or FIXED.get(subrole) or FIXED.get(role, "")
        if not name and info["AXTitleUIElement"] is not None:
            # 表单里的输入框常由旁边的一段文字作标签。
            name = self.text(info["AXTitleUIElement"])
        hint = clean(info["AXPlaceholderValue"]) or clean(info["AXHelp"])
        states = []
        if info["AXSelected"] is True:
            states.append("selected")
        # 浏览器给每个节点都报"未展开"，只有展开着的才值得一提。
        if info["AXExpanded"] is True:
            states.append("expanded")
        if kind == "menuitem" and clean(info["AXMenuItemMarkChar"]):
            states.append("checked")
        value = ""
        # 密码框的内容不读。多行文本可能是整篇文档，画面上已经有了，也不读。
        secret = subrole == "AXSecureTextField" or role == "AXTextArea"
        flagged = kind in TOGGLES or kind == "tab" or role == "AXDisclosureTriangle"
        if flagged or (kind in VALUED and not secret):
            raw = self.tree.get(node, "AXValue")
            if role == "AXDisclosureTriangle":
                if not states:
                    states.append("expanded" if raw else "collapsed")
            elif kind in TOGGLES:
                # 浏览器在基础模式下不给勾选状态，取值是空字符串。读不到就不写，不能当成未勾选。
                if isinstance(raw, bool | int | float):
                    states.insert(0, "checked" if raw else "unchecked")
            elif kind == "tab":
                if raw and not isinstance(raw, str) and "selected" not in states:
                    states.append("selected")
            elif isinstance(raw, int | float) and not isinstance(raw, bool):
                value = f"{raw:g}"
            else:
                value = clean(raw)
        item = dict(
            role=kind,
            name=name,
            hint="" if hint == name else hint,
            value=value,
            box=seen,
            focused=info["AXFocused"] is True,
            disabled=info["AXEnabled"] is False,
            states=states[:3],
            layer=layer,
            pid=pid,
            bar=bar and layer is None,
            parent=owner,
        )
        self.entries.append(item)
        return item

    def text(self, node):
        info = self.tree.batch(node, ("AXTitle", "AXDescription", "AXValue"))
        if not info:
            return ""
        return clean(info["AXTitle"]) or clean(info["AXDescription"]) or clean(info["AXValue"])

    def label(self, node, info, role, naming):
        """这个节点能不能给上层控件当名字。行只认里面的文字，不拿图标和别的控件的名字。"""
        if not naming and role not in ("AXStaticText", "AXTextField"):
            return ""
        text = clean(info["AXTitle"]) or clean(info["AXDescription"])
        if not text and role in ("AXStaticText", "AXTextField"):
            text = clean(self.tree.get(node, "AXValue"))
        return text

    def side(self, node, clip):
        """相对可视范围的位置：-1 在前面（上方或左侧），1 在后面，0 可能看得见。"""
        self.count += 1
        box = frame(self.tree.batch(node, PLACE))
        if not box:
            return 0
        if box[1] + box[3] <= clip[1] + 1 or box[0] + box[2] <= clip[0] + 1:
            return -1
        if box[1] >= clip[1] + clip[3] - 1 or box[0] >= clip[0] + clip[2] - 1:
            return 1
        return 0

    def span(self, children, clip):
        """长列表里可能看得见的一段。假定子节点按从上到下或从左到右排列，抽查不符时整段都看。"""
        total = len(children)
        low, high = 0, total
        while low < high:
            middle = (low + high) // 2
            if self.side(children[middle], clip) < 0:
                low = middle + 1
            else:
                high = middle
        first, high = low, total
        while low < high:
            middle = (low + high) // 2
            if self.side(children[middle], clip) > 0:
                high = middle
            else:
                low = middle + 1
        outside = [*range(0, first), *range(low, total)]
        for index in outside[:: max(1, len(outside) // 6)][:6]:
            if self.side(children[index], clip) == 0:
                return 0, total
        return max(0, first - 1), min(total, low + 1)

    def pick(self, children, clip, top):
        """决定进哪些子节点，返回 (节点, 是否在头尾) 的列表。

        头两个和末四个即使不在可视范围内也进去看。网页的弹层常挂在文档末尾一个没有大小的
        容器里，和滚出视口的内容在位置上分不出来。
        """
        total = len(children)
        keep = range(total)
        if total > LONG and clip:
            first, last = self.span(children, clip)
            if last - first > CHILDREN:
                last = first + CHILDREN
                self.truncated = True
            keep = sorted({*range(min(2, total)), *range(first, last), *range(total - 4, total)})
        picked = [(children[i], i < 2 or i >= total - 4) for i in keep]
        if top:
            # 网页最外层先看末尾，弹层不会因为前面的内容用完额度而漏掉。
            picked = picked[-4:] + picked[:-4]
        return picked

    def walk(self, root, pid, *, layer=None, bar=False, native=False):
        """从 root 往下读。native 表示遇到的菜单、对话框一定是系统的，不是网页里的标注。"""
        self.walked.add(root)
        queue = deque([Step(root, layer=layer)])
        pages = deque()
        while queue or pages:
            if self.spent():
                return
            if not queue:
                queue.append(pages.popleft())
            step = queue.popleft()
            node, clip, owner, layer, naming = step[:5]
            if (naming and owner["name"]) or (node in self.walked and node != root):
                continue
            self.count += 1
            info = self.tree.batch(node, ATTRS)
            role = info and info["AXRole"]
            if not isinstance(role, str):
                continue
            top = role == "AXWebArea" and not step.web
            if top and queue:
                # 网页留到外层的工具栏、侧栏读完之后，时间不够时丢的是网页靠后的部分。
                pages.append(step)
                self.count -= 1
                continue
            web = step.web or top
            path = (*step.path, node) if web else ()
            box = frame(info)
            seen = (intersect(box, clip) if clip else box) if box else None
            if box and (seen is None or min(seen[2:]) < 2):
                if not step.web:
                    # 有大小而完全在可视范围之外的不看。没有大小的容器，子控件可能画在它外面。
                    if seen is None and min(box[2:]) >= 2:
                        continue
                elif not step.edge or self.hidden >= HIDDEN:
                    continue
                else:
                    self.hidden += 1
                seen = None
            # 网页里的菜单只是一种标注，条目可以画在它的范围之外。
            if role in VIEWPORT and box and (seen or clip) and not (step.web and role == "AXMenu"):
                if not seen:
                    continue
                clip = seen
            # 知道窗口叠放时，浮层由 surfaces 从窗口列表里找。这里只管菜单栏下面的菜单，
            # 以及不知道叠放关系的情形。网页里标成菜单的元素画在页面内，不算浮层。
            if role in LAYERS and box and layer is None and (native or not self.stack):
                layer = LAYERS[role]
                self.covers.append(box)
            if web and seen:
                self.records.append((path, seen))
            item = None
            if not naming and seen:
                item = self.entry(node, info, role, seen, layer, pid, bar, owner)
                if item and web:
                    item["path"] = path
            if owner is not None and not owner["name"]:
                owner["name"] = self.label(node, info, role, naming)
                # 行里只是用来显示名称的输入框由这一行代表，不重复列出。
                if owner["name"] and item and item["role"] == "textbox" and not item["focused"]:
                    self.entries.remove(item)
            if role in OPAQUE or naming == 1:
                continue
            below = Step(node, clip, owner, layer, naming, web, True, path)
            if role in ("AXMenuBarItem", "AXMenuItem"):
                # 菜单没打开时里面的条目也在树上，只有选中的那一项才展开着。
                found = self.tree.children(node) if info["AXSelected"] is True else []
                steps = [below._replace(node=child, owner=None, naming=0) for child in found]
            elif item is not None and role != "AXRow":
                # 叶子控件。没有名字时到里面的文字或图片上找，找两层为止。
                found = [] if item["name"] else self.tree.children(node, 8)
                steps = [below._replace(node=child, owner=item, naming=2) for child in found]
            else:
                if naming:
                    below = below._replace(naming=naming - 1)
                elif item is not None:
                    below = below._replace(owner=item)
                found = info["AXVisibleRows"] or info["AXVisibleChildren"]
                if isinstance(found, list):
                    # 表格和列表自己报了可见的那几项，不用再找。
                    picked = self.pick(found, None, top)
                else:
                    found = self.tree.children(node)
                    if len(found) >= FETCH:
                        self.truncated = True
                    picked = self.pick(found, clip, top)
                steps = [below._replace(node=child, edge=edge) for child, edge in picked]
            # 网页按文档顺序一路读到底，原生界面一层一层读。
            if web:
                queue.extendleft(reversed(steps))
            else:
                queue.extend(steps)

    def surfaces(self, app, pid, window, home):
        """读本应用浮在当前窗口上面的小窗口：菜单、弹出框、附着的对话框、浮动面板。

        这些浮层各占一个窗口。问应用那个位置上是谁，再往上找到浮层的根。问到的仍是当前窗口
        里的东西，说明应用的命中测试不认这个浮层，例如浏览器的气泡，那就按普通内容对待。
        """
        mine = [(box, level) for owner, box, level in self.stack if owner == pid]
        # 排在当前窗口前面的才是浮在它上面的。对不上当前窗口时只认菜单，菜单一定在最上面。
        front = next((i for i, (box, _) in enumerate(mine) if home and near(box, home)), 0)
        boxes = [box for i, (box, level) in enumerate(mine) if i < front or level == MENU_LEVEL]
        for box in boxes[:6]:
            if self.spent():
                return
            node = self.tree.hit(app, *centre(box))
            for _ in range(12):
                info = self.tree.batch(node, ("AXRole", "AXParent")) if node is not None else None
                self.count += 1
                role = info and info["AXRole"]
                if role in LAYERS or (role == "AXWindow" and node != window):
                    if node not in self.walked:
                        self.covers.append(box)
                        self.walk(node, pid, layer=LAYERS.get(role, "panel"), native=True)
                    break
                if role in (None, "AXWindow", "AXApplication"):
                    break
                node = info["AXParent"]

    def probe(self, app, item):
        """问应用这个控件的中心点上最靠前的是谁。

        是它自己或者它里面的东西返回 True。是别的分支上的东西，返回 (它所在的分支, 盖住它的
        分支)。说不清返回 None。
        """
        path = item["path"]
        level = {node: index for index, node in enumerate(path)}
        node, previous = self.tree.hit(app, *centre(item["box"]), web=True), None
        for _ in range(24):
            if node is None:
                return None
            if node == path[-1]:
                return True
            if node in level:
                # 命中的是它的上层容器，说明这一点上它本身点不到，原因不明。
                return (path[level[node] + 1], previous) if previous is not None else None
            self.count += 1
            previous, node = node, self.tree.get(node, "AXParent")
        return None

    def settle(self, app, pid):
        """网页里范围重叠的分支分出前后，给被盖住的控件做上记号。"""
        items = [item for item in self.entries if "path" in item and item["pid"] == pid]
        if not items or self.truncated:
            return
        boxes = np.array([box for _, box in self.records], dtype=float)
        left, top = boxes[:, 0], boxes[:, 1]
        right, bottom = left + boxes[:, 2], top + boxes[:, 3]
        tests = 0
        for item in items:
            x, y = centre(item["box"])
            path = item["path"]
            pairs = set()
            for index in np.nonzero((left <= x) & (x < right) & (top <= y) & (y < bottom))[0]:
                other = self.records[index][0]
                level = diverge(path, other)
                if level is not None:
                    pairs.add((path[level], other[level]))
            now = time.monotonic()
            known = [self.order.get(pair) for pair in pairs]
            known = [entry[0] if entry and now - entry[1] < REMEMBER else None for entry in known]
            if False in known:
                item["hidden"] = True
            if False in known or None not in known:
                continue
            if tests >= TESTS or now > self.deadline + 0.15:
                continue
            tests += 1
            verdict = self.probe(app, item)
            if verdict is True:
                # 这一点上它在最上面，重叠在这里的其它分支都在它下面。
                for ours, theirs in pairs:
                    self.order[ours, theirs] = (True, now)
                    self.order[theirs, ours] = (False, now)
            elif verdict:
                ours, theirs = verdict
                self.order[ours, theirs] = (False, now)
                self.order[theirs, ours] = (True, now)
                item["hidden"] = True
        if len(self.order) > 4096:
            self.order.clear()

    def covered(self, item):
        """这一点上最靠前的窗口属于别的进程，或者本应用的浮层盖在上面，控件就点不到。"""
        if item.get("hidden"):
            return True
        point = centre(item["box"])
        if item["layer"] is None and any(inside(point, box) for box in self.covers):
            return True
        for pid, box, _ in self.stack:
            if inside(point, box):
                return pid != item["pid"]
        return False

    def result(self, focus):
        # 行里没有文字就没有名字，模型用不上。
        items = [item for item in self.entries if item["name"] or item["role"] != "row"]
        for exclusive in EXCLUSIVE:
            if any(item["layer"] == exclusive for item in items):
                items = [item for item in items if item["layer"] == exclusive or item["bar"]]
                break
        items = [item for item in items if item["bar"] or not self.covered(item)]
        # 两个互不包含的控件，中心都落在对方范围内，说明一个被另一个盖住了。辅助功能接口
        # 不给前后关系，分不清谁在上面，两个都不列。常见于滚到吸顶栏下面的网页内容。
        spots = [centre(item["box"]) for item in items]
        hidden = set()
        for i, a in enumerate(items):
            for j in range(i + 1, len(items)):
                b = items[j]
                if not inside(spots[i], b["box"]) or not inside(spots[j], a["box"]):
                    continue
                if a["parent"] is not b and b["parent"] is not a and a["bar"] == b["bar"]:
                    hidden.update((i, j))
        items = [item for index, item in enumerate(items) if index not in hidden]

        # 浮层在前，其余按从上到下、从左到右，菜单栏在最后并且不被截掉。
        def order(item):
            return (0 if item["layer"] else 1, round(item["box"][1] / 12), item["box"][0])

        bar = sorted((item for item in items if item["bar"]), key=order)[:BAR]
        rest = sorted((item for item in items if not item["bar"]), key=order)
        room = LIMIT - len(bar)
        elements = []
        for item in rest[:room] + bar:
            left, top, width, height = item["box"]
            elements.append(
                dict(
                    role=item["role"],
                    name=item["name"],
                    hint=item["hint"],
                    value=item["value"],
                    x=int(left - self.origin[0]),
                    y=int(top - self.origin[1]),
                    w=max(1, int(width)),
                    h=max(1, int(height)),
                    focused=item["focused"],
                    disabled=item["disabled"],
                    states=item["states"],
                )
            )
        return dict(
            focus=focus,
            truncated=self.truncated or len(rest) > room,
            elements=elements,
        )


def window_of(tree, app, box):
    """应用里位置和大小与给定区域相符的窗口。用于只采集一个窗口的测试环境。"""
    for window in tree.get(app, "AXWindows") or []:
        got = frame(tree.batch(window, PLACE))
        if got and near(got, box):
            return window
    return None


def read(
    tree,
    pid,
    origin,
    size,
    stack,
    *,
    window=None,
    skip=None,
    front=True,
    menubar=True,
    budget=BUDGET,
    memory=None,
):
    """读出进程 pid 当前可见的控件，返回 Client 上报控件表所用的字典。

    window 给出时只读位置相符的那个窗口。skip 是助手自己的进程，键盘焦点在它的输入条里时
    按目标应用自己记的焦点算。front 为假表示这个应用不在前台，不读菜单栏和别的进程的浮窗。
    menubar 为假表示菜单栏此刻没有显示，例如全屏时。memory 是一个字典，在多次读取之间
    保留网页里各分支的前后关系，省掉重复的命中测试。
    """
    reader = Reader(tree, origin, size, stack, budget, memory)
    app = tree.application(pid)
    # 浏览器和 Electron 应用被问到应用角色之后才公开网页里的控件。
    tree.get(app, "AXRole")
    focused = tree.get(tree.system, "AXFocusedUIElement") if front else None
    holder = tree.pid(focused) if focused is not None else None
    if focused is None or holder in (None, skip):
        focused, holder = tree.get(app, "AXFocusedUIElement"), pid
    info = tree.batch(focused, ("AXRole", "AXSubrole")) if focused is not None else None
    focus_name = focus_label(tree, focused) if focused is not None else ""
    if window is not None:
        target = window_of(tree, app, window)
    else:
        target = (
            tree.get(app, "AXFocusedWindow")
            or tree.get(app, "AXMainWindow")
            or next(iter(tree.get(app, "AXWindows") or []), None)
        )
        if holder != pid:
            # 键盘焦点在别的进程的窗口里，例如聚焦搜索。那个窗口浮在最上面，先读它。
            floating = tree.get(focused, "AXWindow")
            if floating is not None:
                reader.walk(floating, holder, layer="floating")
    # 浮层先读，节点数和时间不够时丢的是它们后面的内容。
    reader.surfaces(
        app, pid, target, frame(tree.batch(target, PLACE)) if target is not None else None
    )
    if window is None and front and menubar:
        bar = tree.get(app, "AXMenuBar")
        if bar is not None:
            reader.walk(bar, pid, bar=True, native=True)
    if target is not None:
        reader.walk(target, pid)
    reader.settle(app, pid)
    result = reader.result(typable(info))
    result["focus_name"] = focus_name
    return result
