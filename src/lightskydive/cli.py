import argparse
import asyncio
import sys
from pathlib import Path

from aiohttp import web

from .config import Settings
from .server import application


def main():
    parser = argparse.ArgumentParser(prog="lightskydive")
    modes = parser.add_subparsers(dest="cmd", required=True)
    server = modes.add_parser("serve", help="运行本机媒体网关及会话服务")
    server.add_argument("config", type=Path)
    server.add_argument("--port", type=int, default=8787)
    server.add_argument("--rtc", action="store_true")
    mac = modes.add_parser("mac")
    mac.add_argument("--server", default="http://127.0.0.1:8787")
    mac.add_argument("--transport", choices=("ws", "rtc"), default="ws")
    mac.add_argument("--voice", action=argparse.BooleanOptionalAction, default=True)
    mac.add_argument("--minimal", action=argparse.BooleanOptionalAction, default=True)
    commands = parser.parse_args()
    if commands.cmd == "serve":
        settings = Settings.load(commands.config)
        web.run_app(
            application(settings, rtc=commands.rtc),
            host="127.0.0.1",
            port=commands.port,
            access_log=None,
        )
    elif commands.cmd == "mac":
        if sys.platform != "darwin":
            parser.error("需要 macOS")
        from .native import launch

        asyncio.run(launch(commands.server, commands.transport, commands.voice, commands.minimal))
