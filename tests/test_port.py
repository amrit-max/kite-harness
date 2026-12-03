import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import httpx
import httpx2
from anthropic import Anthropic
from openai import APIError, OpenAI

from kite.agent import run_agent
from kite.main import main
from kite.providers import AnthropicProvider, FakeProvider, OpenAICompatibleProvider, get_provider
from kite.tools import build_tools, truncate_tail


def reply(*blocks, stop="stop"):
    return {
        "role": "assistant",
        "content": list(blocks),
        "usage": {"input": 0, "output": 0},
        "stopReason": stop,
    }


def call(name, **arguments):
    return {"type": "toolCall", "id": "call_1", "name": name, "arguments": arguments}


class FixtureTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "a.txt").write_bytes(b"needle\r\nNEEDLE\n")
        (self.root / "src").mkdir()
        (self.root / "src" / "b.txt").write_bytes(b"other\nneedle\n")
        (self.root / "binary.txt").write_bytes(b"\0needle")
        (self.root / ".hidden.txt").write_bytes(b"needle")
        (self.root / "node_modules").mkdir()
        (self.root / "node_modules" / "ignored.txt").write_bytes(b"needle")
        self.tools = build_tools(self.root)
        self.by_name = {tool.name: tool.execute for tool in self.tools}

    def test_file_tools(self):
        self.assertEqual(
            list(self.by_name), ["bash", "read", "ls", "grep", "stat", "find"]
        )
        self.assertEqual(self.by_name["read"]({"path": "a.txt"}), "needle\r\nNEEDLE\n")
        self.assertEqual(self.by_name["ls"]({"maxDepth": 1}), "a.txt\nbinary.txt\nsrc/")
        self.assertEqual(self.by_name["ls"]({"dirsOnly": True}), "src/")
        self.assertEqual(
            self.by_name["grep"]({
                "pattern": "NEEDLE", "ignoreCase": True, "glob": "**/*.txt", "maxMatches": 3,
            }),
            "a.txt:1:needle\r\na.txt:2:NEEDLE\nsrc/b.txt:2:needle\n[truncated at 3 matches]",
        )
        self.assertTrue(self.by_name["grep"]({"pattern": "["}).startswith("invalid regex: "))
        self.assertEqual(self.by_name["grep"]({"pattern": "absent"}), "(no matches)")
        self.assertEqual(
            self.by_name["find"]({"glob": "**/*.txt", "regex": "[ab]\\.txt$", "type": "file"}),
            "a.txt\nsrc/b.txt",
        )
        self.assertEqual(
            self.by_name["find"]({"name": "HIDDEN", "includeHidden": True}), ".hidden.txt",
        )
        self.assertIn("type: file\nsize: 15 bytes (15 B)", self.by_name["stat"]({"path": "a.txt"}))
        self.assertIn("type: directory", self.by_name["stat"]({"path": "src"}))
        stat_tool = next(tool for tool in self.tools if tool.name == "stat")
        self.assertNotIn("path", stat_tool.parameters.get("required", ()))
        self.assertEqual(stat_tool.execute({}), stat_tool.execute({"path": "."}))

    def test_bash_results(self):
        bash = self.by_name["bash"]
        result = bash({"command": "cat a.txt; printf error >&2"})
        self.assertIn("needle", result.content)
        self.assertIn("error\n[exit code: 0]", result.content)
        self.assertFalse(result.is_error)

        started_at = monotonic()
        result = bash({"command": "printf started; sleep 10; printf finished", "timeout": 1})
        self.assertTrue(result.is_error)
        self.assertIn("started", result.content)
        self.assertIn("[timed out after 1s]", result.content)
        self.assertNotIn("finished", result.content)
        self.assertLess(monotonic() - started_at, 8)

        with patch("kite.tools.find_bash", return_value=str(self.root / "missing-bash")):
            result = bash({"command": ":"})
        self.assertTrue(result.is_error)
        self.assertTrue(result.content.startswith("failed to start bash:"))

    def test_only_the_output_tail_is_retained(self):
        self.assertEqual(truncate_tail("1\n2\n3", max_lines=2),
                         "[truncated: showing the last 2 of 3 lines]\n2\n3")
        self.assertTrue(truncate_tail("ééé", max_bytes=5).endswith("\néé"))

    def test_agent_redacts_a_credential_split_across_streamed_words(self):
        dummy = "fixture-only-token"

        class SplitProvider(FakeProvider):
            def stream(self, messages, model, system, tools):
                yield {"type": "text_delta", "delta": "Value: fixture-"}
                yield {"type": "text_delta", "delta": "only-token."}
                yield {"type": "done", "message": reply({"type": "text", "text": f"Value: {dummy}."})}

        messages = [{"role": "user", "content": f"Token {dummy}"}]
        with patch.dict(os.environ, {"FIXTURE_API_KEY": dummy}):
            events = list(run_agent(SplitProvider([]), messages, []))
        self.assertNotIn(dummy, repr(events))
        text = "".join(event["delta"] for event in events if event["type"] == "text")
        self.assertEqual(text, "Value: [redacted].")

    def test_fake_provider_and_bash_error_through_agent(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                provider = FakeProvider([
                    reply(call("bash", command="printf failed >&2; exit 7"), stop="toolUse"),
                    reply({"type": "text", "text": "Done"}),
                ])
                messages = [{"role": "user", "content": "Run the check."}]
                tools = build_tools(self.root, legacy_bash_errors=legacy)
                events = list(run_agent(provider, messages, tools))
                self.assertEqual(
                    [event["type"] for event in events],
                    ["message", "turn_end", "tool_start", "tool_end", "message", "text", "message", "turn_end"],
                )
                self.assertEqual(events[3]["isError"], not legacy)
                self.assertEqual(messages[2], {
                    "role": "toolResult", "toolCallId": "call_1", "toolName": "bash",
                    "content": "failed\n[exit code: 7]", "isError": not legacy,
                })

    def test_unknown_tool_and_turn_limit(self):
        provider = FakeProvider([reply(call("missing"), stop="toolUse")])
        messages = [{"role": "user", "content": "Try the missing tool."}]
        with self.assertRaisesRegex(RuntimeError, "Stopped after 1 turns"):
            list(run_agent(provider, messages, self.tools, max_turns=1))
        self.assertTrue(messages[-1]["isError"])
        self.assertIn("missing", messages[-1]["content"])

    def test_cli_consumes_agent_events(self):
        provider = FakeProvider([reply({"type": "text", "text": "Hello"})])
        with patch("kite.main.get_provider", return_value=provider), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["-p", "Say hello", "--model", "example"]), 0)
        self.assertIn("Hello", output.getvalue())
        self.assertIn("fake ... example ... 0 ... 0 ... stop", output.getvalue())

    def test_bare_cli_uses_groq_and_keeps_successful_turns(self):
        histories = []

        class RecordingProvider(FakeProvider):
            def stream(self, messages, model, system, tools):
                histories.append(list(messages))
                yield from super().stream(messages, model, system, tools)

        def provider(_name):
            return RecordingProvider([reply({"type": "text", "text": "Done"})])

        with (
            patch.dict(os.environ, {"GROQ_API_KEY": "fixture-token"}),
            patch("kite.main.load_project_env"),
            patch("kite.main.get_provider", side_effect=[provider("groq"), ValueError("Bad tool call"), provider("groq")])
            as factory,
            patch("builtins.input", side_effect=["first", "bad turn", "follow up", "/exit"]),
            redirect_stdout(io.StringIO()),
            patch("sys.stderr", new_callable=io.StringIO) as stderr,
        ):
            self.assertEqual(main([]), 0)
        self.assertEqual([call.args for call in factory.call_args_list], [("groq",)] * 3)
        self.assertEqual([message["role"] for message in histories[1]], ["user", "assistant", "user"])
        self.assertEqual(histories[1][0]["content"], "first")
        self.assertEqual(histories[1][-1]["content"], "follow up")
        self.assertIn("Bad tool call", stderr.getvalue())


class ProviderTests(unittest.TestCase):
    def test_groq_recovers_once_from_tool_validation_failure(self):
        def stream_event(delta, finish=None):
            return {
                "id": "chunk", "model": "test", "created": 0, "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }

        def streaming(*events):
            data = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
            return httpx.Response(200, text=data + "data: [DONE]\n\n",
                                  headers={"content-type": "text/event-stream"})

        error = {"error": {
            "message": "tool call validation failed: missing properties: 'command'",
            "code": "tool_use_failed",
            "failed_generation": "Discard this invalid generation",
        }}
        for mode in ("http", "stream", "persistent"):
            with self.subTest(mode=mode):
                requests = []
                commands = []

                def respond(request):
                    requests.append(json.loads(request.content))
                    if len(requests) == 1 or mode == "persistent":
                        if mode == "stream":
                            return streaming(stream_event({"content": "Checking. "}), error)
                        return httpx.Response(400, json=error)
                    if len(requests) == 2:
                        return streaming(stream_event({"tool_calls": [{
                            "index": 0, "id": "valid", "function": {
                                "name": "bash", "arguments": json.dumps({"command": "printf done"}),
                            },
                        }]}, "tool_calls"))
                    return streaming(stream_event({"content": "Done."}, "stop"))

                def execute(args):
                    commands.append(args["command"])
                    return "done"

                bash = next(tool for tool in build_tools() if tool.name == "bash")
                tools = [replace(bash, execute=execute)]
                messages = [{"role": "user", "content": "Run the setup."}]
                with OpenAI(api_key="test", http_client=httpx.Client(
                    transport=httpx.MockTransport(respond),
                )) as client:
                    provider = OpenAICompatibleProvider(client, "groq", "test")
                    agent = run_agent(provider, messages, tools, system="Keep existing files.")
                    if mode == "persistent":
                        with self.assertRaises(APIError):
                            list(agent)
                    else:
                        list(agent)

                self.assertIn("Keep existing files.", requests[1]["messages"][0]["content"])
                self.assertIn("bash: command", requests[1]["messages"][0]["content"])
                self.assertEqual(requests[0]["messages"][1:], requests[1]["messages"][1:])
                self.assertEqual(requests[1]["tools"][0]["function"]["parameters"]["required"], ["command"])
                self.assertNotIn("Discard this invalid generation", json.dumps(requests[1]))
                self.assertEqual(len(requests), 2 if mode == "persistent" else 3)
                self.assertEqual(commands, [] if mode == "persistent" else ["printf done"])

    def mock_transport(self, events, named_events=False):
        http = httpx2 if named_events else httpx
        requests = []
        lines = []
        for event in events:
            if named_events:
                lines.append(f"event: {event['type']}\n")
            lines.append(f"data: {json.dumps(event)}\n\n")
        if not named_events:
            lines.append("data: [DONE]\n\n")

        def respond(request):
            requests.append(request)
            return http.Response(
                200, text="".join(lines), headers={"content-type": "text/event-stream"},
            )

        client = http.Client(transport=http.MockTransport(respond))
        self.addCleanup(client.close)
        return client, requests

    def test_provider_registry(self):
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key", "GROQ_API_KEY": "test-key"}):
            native = get_provider("anthropic")
            compat = get_provider("anthropic-openai")
            groq = get_provider("groq")
        for provider in (native, compat, groq):
            self.addCleanup(provider.client.close)
        self.assertEqual(native.default_model, "claude-sonnet-5")
        self.assertEqual(str(compat.client.base_url), "https://api.anthropic.com/v1/")
        self.assertEqual(str(groq.client.base_url), "https://api.groq.com/openai/v1/")
        self.assertEqual(groq.default_model, "qwen/qwen3.8-27b")

    def test_openai_compatible_stream_and_history(self):
        def chunk(delta=None, finish=None, usage=None):
            return {
                "id": "chunk", "model": "test", "created": 0, "object": "chat.completion.chunk",
                "choices": [] if delta is None else [
                    {"index": 0, "delta": delta, "finish_reason": finish},
                ],
                "usage": usage,
            }

        client, requests = self.mock_transport([
            chunk({"content": "Checking"}),
            chunk({"tool_calls": [
                {"index": 1, "id": "second", "function": {"name": "stat", "arguments": '{"path":'}},
                {"index": 0, "id": "first", "function": {"name": "read", "arguments": '{"path":'}},
            ]}),
            chunk({"tool_calls": [
                {"index": 0, "function": {"arguments": '"a.txt"}'}},
                {"index": 1, "function": {"arguments": '"b.txt"}'}},
            ]}, finish="tool_calls"),
            chunk(usage={"prompt_tokens": 15, "completion_tokens": 7, "total_tokens": 22}),
        ])
        provider = OpenAICompatibleProvider(OpenAI(api_key="test", http_client=client), "groq", "test")
        tool = next(tool for tool in build_tools() if tool.name == "read")
        messages = [
            {"role": "user", "content": "Read a file"},
            reply(call("read", path="notes.txt"), stop="toolUse"),
            {"role": "toolResult", "toolCallId": "call_1", "toolName": "read",
             "content": "some notes", "isError": False},
        ]
        events = list(provider.stream(messages, "override", "System prompt", [tool]))
        self.assertEqual(events[0], {"type": "text_delta", "delta": "Checking"})
        self.assertEqual(events[1]["message"], {
            "role": "assistant", "content": [
                {"type": "text", "text": "Checking"},
                {"type": "toolCall", "id": "first", "name": "read", "arguments": {"path": "a.txt"}},
                {"type": "toolCall", "id": "second", "name": "stat", "arguments": {"path": "b.txt"}},
            ],
            "usage": {"input": 15, "output": 7}, "stopReason": "toolUse",
        })
        request = json.loads(requests[0].content)
        self.assertEqual(request["model"], "override")
        self.assertEqual(request["messages"][0], {"role": "system", "content": "System prompt"})
        self.assertEqual(request["messages"][-1]["tool_call_id"], "call_1")
        self.assertEqual(
            json.loads(request["messages"][2]["tool_calls"][0]["function"]["arguments"]),
            {"path": "notes.txt"},
        )
        self.assertEqual(request["tools"][0]["function"]["parameters"]["required"], ["path"])

    def test_native_anthropic_stream_and_tool_results(self):
        client, requests = self.mock_transport([
            {"type": "message_start", "message": {
                "id": "msg", "model": "test", "role": "assistant", "type": "message",
                "content": [], "stop_reason": None, "stop_sequence": None,
                "usage": {"input_tokens": 18, "output_tokens": 1},
            }},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Next"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": {
                "type": "tool_use", "id": "next_call", "name": "read", "input": {},
            }},
            {"type": "content_block_delta", "index": 1,
             "delta": {"type": "input_json_delta", "partial_json": '{"path":'}},
            {"type": "content_block_delta", "index": 1,
             "delta": {"type": "input_json_delta", "partial_json": '"a.txt"}'}},
            {"type": "content_block_stop", "index": 1},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None},
             "usage": {"output_tokens": 6}},
            {"type": "message_stop"},
        ], named_events=True)
        provider = AnthropicProvider(Anthropic(api_key="test", http_client=client))
        messages = [
            {"role": "user", "content": "Read two files"},
            reply(call("read", path="missing.txt"), {**call("ls"), "id": "call_2"}, stop="toolUse"),
            {"role": "toolResult", "toolCallId": "call_1", "toolName": "read",
             "content": "File not found", "isError": True},
            {"role": "toolResult", "toolCallId": "call_2", "toolName": "ls",
             "content": "a.txt", "isError": False},
        ]
        events = list(provider.stream(messages, "test", "System prompt", build_tools()))
        self.assertEqual(events[0], {"type": "text_delta", "delta": "Next"})
        self.assertEqual(events[1]["message"], {
            "role": "assistant", "content": [
                {"type": "text", "text": "Next"},
                {"type": "toolCall", "id": "next_call", "name": "read", "arguments": {"path": "a.txt"}},
            ],
            "usage": {"input": 18, "output": 6}, "stopReason": "toolUse",
        })
        request = json.loads(requests[0].content)
        self.assertEqual(request["system"], "System prompt")
        self.assertEqual(request["max_tokens"], 4096)
        self.assertEqual(len(request["messages"]), 3)
        self.assertEqual(
            [result["is_error"] for result in request["messages"][-1]["content"]], [True, False],
        )
        self.assertEqual(request["tools"][1]["input_schema"]["required"], ["path"])


if __name__ == "__main__":
    unittest.main()
