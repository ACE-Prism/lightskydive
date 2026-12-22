#!/usr/bin/env bash
set -euo pipefail
if [[ "$(uname -s)" != Linux || "$(id -u)" != 0 || ! -e /.dockerenv ]]; then
  printf '%s\n' '仅用于 Debian Bookworm 语音识别镜像。' >&2
  exit 1
fi
export DEBIAN_FRONTEND=noninteractive
sed -i 's#http://deb.debian.org#https://mirrors.tuna.tsinghua.edu.cn#g' /etc/apt/sources.list.d/debian.sources
apt-get update
apt-get install -y --no-install-recommends libportaudio2 libgomp1
python3 -m pip install --no-cache-dir --index-url https://pypi.tuna.tsinghua.edu.cn/simple uv
export UV_PROJECT_ENVIRONMENT=/opt/osd
uv export --frozen --no-emit-project --extra voice -o /tmp/osd-locked.txt >/dev/null
uv venv --allow-existing /opt/osd
uv pip sync --python /opt/osd/bin/python --default-index https://pypi.tuna.tsinghua.edu.cn/simple --require-hashes /tmp/osd-locked.txt
uv pip install --python /opt/osd/bin/python --default-index https://pypi.tuna.tsinghua.edu.cn/simple --no-deps --editable .
