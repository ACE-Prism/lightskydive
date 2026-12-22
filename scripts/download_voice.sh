#!/usr/bin/env bash
set -euo pipefail
dest=${1:?请指定本地识别模型目录}
url=https://www.modelscope.cn/models/pkufool/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/resolve/master
mkdir -p "$dest/test_wavs"
cd "$dest"
verify() {
  if command -v sha256sum >/dev/null 2>&1; then
    printf '%s  %s\n' "$1" "$2" | sha256sum -c -
  else
    printf '%s  %s\n' "$1" "$2" | shasum -a 256 -c -
  fi
}
fetch() {
  local path=$1 sum=$2
  if [[ -e "$path" ]]; then
    verify "$sum" "$path"
    return
  fi
  curl -fLsS -C - --connect-timeout 15 --retry 3 --output "$path.part" "$url/$path"
  verify "$sum" "$path.part"
  mv "$path.part" "$path"
}
fetch decoder-epoch-99-avg-1.int8.onnx 1a70c593d71e53f023f5f55b0b4cfff5055abb786ee3992e5f63dc2e273cc4fa
fetch encoder-epoch-99-avg-1.int8.onnx 8fa764187a261844f859d7143ebaa563af5d10adfece4c18a8f414c88cba2a9b
fetch joiner-epoch-99-avg-1.int8.onnx 1ed689c5ed19dbaa725d9d191bb4822b5f4855a39e1ffd28cbc1f340d25b2ee0
fetch test_wavs/0.wav 7d93384ca14702cc584a7a33fe2fed92e89e708549161cb12ea38c916882103b
fetch test_wavs/1.wav 8bfb42c963e623ebab31b81ff4404867d07d3102507c87ac14577c4c61663b8c
fetch tokens.txt a8e0e4ec53810e433789b54a5c0134a7eaa2ffca595a6334d54c00da858841d3
