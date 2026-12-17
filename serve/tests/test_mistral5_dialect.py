"""The Mistral 5 dialect against texts of Mistral's own encoder."""

import json
import unittest

from serve.models.mistral5 import MistralParser, MistralTemplate

TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather — été",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
LISTED = (
    '[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "description": "Get weather — été", '
    '"parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]'
    "[/AVAILABLE_TOOLS]"
)
LOW = '[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]'


def call(city):
    return {"id": "x", "function": {"name": "get_weather", "arguments": json.dumps({"city": city})}}


def msg(role, content=None, **more):
    return {"role": role, "content": content, **more}


class Template(unittest.TestCase):
    def check(self, want, messages, **kwargs):
        self.assertEqual(MistralTemplate().render(messages, **kwargs), want)

    def test_history(self):
        self.check(
            '<s>[SYSTEM_PROMPT]Be terse.[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS]'
            "[INST]Hi[/INST]Hello.</s>[INST]Say OK[/INST]",
            [msg("system", "Be terse."), msg("user", "Hi"), msg("assistant", "Hello."), msg("user", "Say OK")],
            reasoning_effort="max",
        )

    def test_default(self):
        self.check(
            '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]2+2=[/INST]', [msg("user", "2+2=")]
        )

    def test_tools(self):
        self.check(
            f"<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]{LISTED}{LOW}[INST]Paris?[/INST]ok"
            '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]get_weather[ARGS]{"city": "Rome"}</s>'
            "[TOOL_RESULTS]22C[/TOOL_RESULTS][TOOL_RESULTS]25C[/TOOL_RESULTS]done</s>[INST]thx[/INST]",
            [
                msg("system", "S"),
                msg("user", "Paris?"),
                msg("assistant", "ok", tool_calls=[call("Paris"), call("Rome")]),
                msg("tool", "22C"),
                msg("tool", "25C"),
                msg("assistant", "done"),
                msg("user", "thx"),
            ],
            tools=[TOOL],
            reasoning_effort="low",
        )

    def test_thinking_stays(self):
        self.check(
            f'<s>{LISTED}{LOW}[INST]a[/INST][THINK]hm[/THINK][TOOL_CALLS]get_weather[ARGS]{{"city": "P"}}</s>'
            "[TOOL_RESULTS]r[/TOOL_RESULTS]",
            [msg("user", "a"), msg("assistant", reasoning_content="hm", tool_calls=[call("P")]), msg("tool", "r")],
            tools=[TOOL],
            reasoning_effort="low",
        )

    def test_rejects(self):
        for kwargs in (dict(reasoning_effort="bad"),):
            with self.assertRaises(ValueError):
                MistralTemplate().render([msg("user", "hello")], **kwargs)
        with self.assertRaises(ValueError):
            MistralTemplate().render([msg("user", [{"type": "image_url"}])])


class Parser(unittest.TestCase):
    def events(self, text, cut, **kwargs):
        p = MistralParser(**kwargs)
        return p.feed(text[:cut]) + p.feed(text[cut:]) + p.finish()

    def text(self, events, kind):
        return "".join(e.text for e in events if e.kind == kind)

    def test_reasoning(self):
        text = "[THINK]checking[/THINK]OK ["
        for i in range(len(text) + 1):
            ev = self.events(text, i)
            self.assertEqual(self.text(ev, "content"), "OK [")
            self.assertEqual(self.text(ev, "reasoning"), "checking")

    def test_calls(self):
        first = {"path": "a", "text": 'has [TOOL_CALLS] and "quotes"'}
        text = f"[THINK]t[/THINK]Now.[TOOL_CALLS]write[ARGS]{json.dumps(first)}[TOOL_CALLS]ls[ARGS]{{}}"
        for i in range(len(text) + 1):
            ev = self.events(text, i, tools=[TOOL])
            done = [e.call for e in ev if e.kind == "tool_call"]
            self.assertEqual([(c.name, c.arguments) for c in done], [("write", first), ("ls", {})])
            self.assertEqual(self.text(ev, "content"), "Now.")
            for c, want in zip(done, (first, {})):
                sent = "".join(e.text for e in ev if e.kind == "tool_args" and e.call.id == c.id)
                self.assertEqual(json.loads(sent), want)

    def test_cut_call_closes(self):
        ev = self.events('[TOOL_CALLS]write[ARGS]{"path": "a", "te', 20, tools=[TOOL])
        self.assertFalse([e for e in ev if e.kind == "tool_call"])
        self.assertEqual(json.loads(self.text(ev, "tool_args")), {"path": "a"})

    def test_no_tools_offered(self):
        ev = self.events("[TOOL_CALLS]x", 4)
        self.assertEqual(self.text(ev, "content"), "[TOOL_CALLS]x")
