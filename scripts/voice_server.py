import argparse
from pathlib import Path

from aiohttp import web

from lightskydive.voice_service import service

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("socket", type=Path)
    args = parser.parse_args()
    if args.socket.parent.stat().st_mode & 0o077:
        parser.error("请用独占的 0700 运行目录")
    web.run_app(service(args.folder), path=str(args.socket), access_log=None)
