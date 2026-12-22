"""把 Transformers 单路贪心生成转换成工具调用和计数事件。"""

import json
import re
import uuid


def record(**payload):
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


def progress(stage, **fields):
    return record(choices=[], cpu_progress=dict(stage=stage, **fields))


def parse(raw, tools):
    types = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in tools}
    calls = []
    for name, body in re.findall(
        r"<tool_call>\s*<function=(\w+)>(.*?)</function>\s*</tool_call>", raw, re.S
    ):
        args = {}
        for k, v in re.findall(r"<parameter=(\w+)>\n?(.*?)\n?</parameter>", body, re.S):
            if k in args:
                raise ValueError("参数重复")
            args[k] = v if types[name][k]["type"] == "string" else json.loads(v)
        calls.append(
            {
                "index": len(calls),
                "id": "call_" + uuid.uuid4().hex,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        )
    return calls


class ToolStreamer:
    def __init__(self, processor, tools, emit):
        self.processor = processor
        self.tools = tools
        self.emit = emit
        self.prompt = True
        self.ids = []
        self.names = []
        self.raw = ""

    def put(self, tokens):
        if self.prompt:
            self.prompt = False
            return
        self.ids.extend(tokens.tolist())
        self.emit(progress("decode", count=len(self.ids)))
        self.raw = (
            self.processor.decode(self.ids, skip_special_tokens=True).split("</think>")[-1].strip()
        )
        if self.raw.endswith("</tool_call>") and self.raw.count("</tool_call>") > len(self.names):
            calls = parse(self.raw, self.tools)
            if len(calls) != len(self.names) + 1:
                raise ValueError("工具调用未能完整解析")
            call = calls[-1]
            self.names.append(call["function"]["name"])
            self.emit(record(choices=[{"delta": {"tool_calls": [call]}}]))

    def end(self):
        if self.raw.count("<tool_call>") != len(self.names):
            raise ValueError("模型回复中的工具调用不完整")
        delta = {"content": self.raw.split("<tool_call>")[0].strip()}
        finish = "tool_calls" if self.names else "stop"
        self.emit(record(choices=[{"delta": delta, "finish_reason": finish}]))
