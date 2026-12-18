"""The Mistral 5 (Tekken v15) dialect.

A reply is an optional `[THINK]` reasoning `[/THINK]`, text, then any number of calls
`[TOOL_CALLS]NAME[ARGS]{...}`, and `</s>`. The prompt states the reasoning effort (low, high or max) in a settings
block before the first message.
"""

from __future__ import annotations

import json

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

OPEN = "[THINK]"
CLOSE = "[/THINK]"
CALL = "[TOOL_CALLS]"
ARGS = "[ARGS]"


IMAGE = "[IMG]"


def _text(content) -> str:
    """A message's text, each picture in it an [IMG] the server expands to the engine's rows."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if part.get("type") == "image":
            parts.append(IMAGE)
        elif part.get("type") == "text":
            parts.append(part["text"])
        else:
            raise ValueError("Nano takes text and images")
    return "".join(parts)


def _arguments(value) -> str:
    if isinstance(value, str):
        return value or "{}"
    return json.dumps(value or {}, ensure_ascii=False)


def _tool(tool: dict) -> dict:
    f = tool.get("function", tool)
    return {
        "type": "function",
        "function": {
            "name": f["name"],
            "description": f.get("description") or "",
            "parameters": f.get("parameters") or {"type": "object", "properties": {}},
        },
    }


class MistralTemplate:
    source = "Mistral 5 Tekken v15 (serve/models/mistral5.py)"

    def render(
        self,
        messages,
        tools=None,
        add_generation_prompt=True,
        enable_thinking=True,
        reasoning_effort=None,
        **kwargs,
    ):
        if not messages:
            raise ValueError("missing messages")
        level = (reasoning_effort or "high") if enable_thinking else "low"
        if level not in ("low", "high", "max"):
            raise ValueError("expected low, high or max reasoning effort")
        body = ["<s>"]
        if messages[0]["role"] == "system":
            body.append("[SYSTEM_PROMPT]" + _text(messages[0].get("content")) + "[/SYSTEM_PROMPT]")
            messages = messages[1:]
        if tools:
            listed = json.dumps([_tool(t) for t in tools], ensure_ascii=False)
            body.append("[AVAILABLE_TOOLS]" + listed + "[/AVAILABLE_TOOLS]")
        body.append("[MODEL_SETTINGS]" + json.dumps({"reasoning_effort": level}) + "[/MODEL_SETTINGS]")
        before = None
        for message in messages:
            role, text = message["role"], _text(message.get("content"))
            if role == "user":
                if before == "user":  # one turn: the model saw users and replies alternate
                    body[-1] = body[-1][: -len("[/INST]")] + "\n\n" + text + "[/INST]"
                else:
                    body.append("[INST]" + text + "[/INST]")
            elif role == "assistant":
                thought = message.get("reasoning_content") or ""
                body.append(OPEN + thought + CLOSE if thought else "")
                body.append(text)
                for call in message.get("tool_calls") or []:
                    f = call["function"]
                    body.append(CALL + f["name"] + ARGS + _arguments(f.get("arguments")))
                body.append("</s>")
            elif role == "tool":
                body.append("[TOOL_RESULTS]" + text + "[/TOOL_RESULTS]")
            elif role == "system":
                body.append("[SYSTEM_PROMPT]" + text + "[/SYSTEM_PROMPT]")
            else:
                raise ValueError(f"unknown role {role!r}")
            before = role
        return "".join(body)


class MistralParser:
    """`state` is "content", "reasoning", "name" (a call's name) or "call" (its arguments)."""

    def __init__(self, tools=None, stream_tools=True):
        self.buf = ""
        self.state = "content"
        self.calls = bool(tools)  # none offered: a call's marker is text
        self.stream_tools = stream_tools
        self._reset()

    def _reset(self):
        self.call = None
        self.raw = ""
        self.sent = 0
        self.json = frontend.JsonPrefix()

    def _prose(self, out) -> bool:
        tags = (CLOSE,) if self.state == "reasoning" else (OPEN, CALL) if self.calls else (OPEN,)
        found = [(i, t) for t in tags if (i := self.buf.find(t)) >= 0]
        if not found:
            n = len(self.buf) - frontend.hold_back(self.buf, tags)
            if n:
                out.append(Event(self.state, self.buf[:n]))
                self.buf = self.buf[n:]
            return False
        i, tag = min(found)
        if i:
            out.append(Event(self.state, self.buf[:i]))
        self.buf = self.buf[i + len(tag) :]
        self.state = {OPEN: "reasoning", CLOSE: "content", CALL: "name"}[tag]
        return True

    def _name(self, out) -> bool:
        i = self.buf.find(ARGS)
        if i < 0:
            return False
        self._reset()
        self.call = ToolCall(name=self.buf[:i].strip(), arguments={})
        self.buf = self.buf[i + len(ARGS) :]
        self.state = "call"
        if self.stream_tools:
            out.append(Event("tool_start", call=self.call))
        return True

    def _arguments(self, out) -> bool:
        # the next call's marker ends the arguments, but not inside one of their strings
        at = self.buf.find(CALL)
        keep = 0 if at >= 0 else frontend.hold_back(self.buf, (CALL,))
        take = at if at >= 0 else len(self.buf) - keep
        self._read(self.buf[:take], out)
        self.buf = self.buf[take:]
        if at < 0:
            return False
        if self.json.state != "end":
            self._read(CALL, out)
            self.buf = self.buf[len(CALL) :]
            return True
        self._end(out)
        self.buf = self.buf[len(CALL) :]
        self.state = "name"
        return True

    def _read(self, text, out):
        self.raw += text
        self.json.feed(text)
        if self.stream_tools and self.json.safe > self.sent:
            out.append(Event("tool_args", self.raw[self.sent : self.json.safe], call=self.call))
            self.sent = self.json.safe

    def _end(self, out):
        try:
            args = json.loads(self.raw)
        except ValueError:
            args = None
        if isinstance(args, dict):
            out.append(Event("tool_call", call=ToolCall(name=self.call.name, arguments=args, id=self.call.id)))
        elif self.stream_tools:  # cut off: what was streamed closes into valid JSON
            close = self.json.closer if self.sent else "{}"
            if close:
                out.append(Event("tool_args", close, call=self.call))
        self._reset()

    def feed(self, delta):
        self.buf += delta
        out = []
        step = {"content": self._prose, "reasoning": self._prose, "name": self._name, "call": self._arguments}
        while step[self.state](out):
            pass
        return out

    def finish(self):
        out = []
        tail, self.buf = self.buf, ""
        if self.state == "call":
            self._read(tail, out)
            self._end(out)
        elif tail and self.state == "name":
            out.append(Event("content", CALL + tail))
        elif tail:
            out.append(Event(self.state, tail))
        self.state = "content"
        return out


class Mistral5(Dialect):
    name = "mistral5"
    image_pad = IMAGE
    image_start = ""                  # every [IMG] is a picture: the server expands it to the engine's rows
    in_engine_vision = True
    uses_template_source = False
    stop_texts = ("</s>",)
    reasoning_close = CLOSE
    call_newlines = 0
    minimal_effort = True
    caps = {
        "supports_tool_calls": True,
        "supports_parallel_tool_calls": True,
        "supports_reasoning_effort": True,
        "supports_system_role": True,
        "supports_preserve_reasoning": True,
    }

    def template_kwargs(self, kwargs):
        # every message's reasoning stays in the prompt, as Mistral's encoder keeps it
        return {k: v for k, v in kwargs.items() if k != "preserve_reasoning"}

    def effort_level(self, level):
        if isinstance(level, int):
            raise ValueError("expected low, high or max reasoning effort")
        return {"minimal": "low", "medium": "high", "xhigh": "max"}.get(level, level)

    def template(self, source):
        return MistralTemplate()

    def parser(self, thinking, tools, stream_tools=True):
        return MistralParser(tools, stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def forced_opening(self, name):
        return CALL if name is None else CALL + name + ARGS
