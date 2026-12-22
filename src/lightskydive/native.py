import asyncio
import sys

from .connection import connect
from .mac import MacDesktop
from .mac_capture import CaptureInterrupted, permissions
from .panel import Panel, application, outcome, pump
from .telemetry import write_stats


async def launch(base, transport, voice=True, minimal=True):
    denied = [name for name, allowed in permissions().items() if not allowed]
    if denied:
        raise RuntimeError("请在系统设置的隐私与安全性中授权 " + "、".join(denied))
    app = application()
    closing = asyncio.Event()
    panel = Panel.alloc().init()
    panel.setup(closing, voice=voice, minimal=minimal)
    desktop = MacDesktop()
    desktop.contains = panel.contains
    gui = asyncio.create_task(pump(app, closing))
    shutdown = asyncio.create_task(closing.wait())

    def notify(event):
        write_stats(event, sys.stderr)
        panel.notify(event)

    try:
        await desktop.refresh()
        while not closing.is_set():
            async with connect(base, desktop, transport, confirm=panel.confirm, notify=notify) as (
                client,
                job,
            ):
                desktop.monitor(client)
                panel.bind(client)
                await asyncio.wait((job, shutdown, gui), return_when=asyncio.FIRST_COMPLETED)
                if gui.done():
                    gui.result()
                if closing.is_set():
                    break
                if panel.voice:
                    panel.voice.set()
                try:
                    result = job.result()
                except (CaptureInterrupted, TimeoutError, OSError) as exc:
                    print(f"desktop interrupted: {type(exc).__name__}", file=sys.stderr, flush=True)
                    if isinstance(exc, CaptureInterrupted):
                        panel.last = f"采集停止 · {exc}"
                    elif isinstance(exc, TimeoutError):
                        panel.last = "采集或通信超时，已停止任务"
                    else:
                        panel.last = f"本机通信中断 · {type(exc).__name__}"
                    panel.update(panel.last)
                    panel.ended("interrupted")
                    result = None
                if result:
                    write_stats(result, sys.stderr)
                    panel.ended(result["reason"], result.get("answer") or "")
                    panel.last = outcome(result["reason"])
                    panel.update(panel.last)
                desktop.close()
                panel.bind(None)
    finally:
        closing.set()
        desktop.close()
        await panel.cleanup()
        await asyncio.gather(gui, shutdown)
