import io
import unittest
from contextlib import redirect_stdout
from time import sleep
from unittest.mock import patch

from rich.console import Console

from kite.ui import SPARKLES, Terminal


class TerminalTests(unittest.TestCase):
    def test_live_output_animates_while_waiting_and_shows_tool_errors(self):
        output = io.StringIO()
        call = {"type": "toolCall", "id": "fixture", "name": "bash", "arguments": {"command": "exit 7"}}

        def events():
            yield {"type": "tool_start", "call": call}
            sleep(0.35)
            yield {"type": "tool_end", "call": call, "result": "1\n2\n3\n4\n5\n[exit code: 7]", "isError": True}
            yield {"type": "text", "delta": "The command failed."}
            yield {"type": "turn_end", "message": {
                "role": "assistant", "content": [{"type": "text", "text": "The command failed."}],
                "usage": {"input": 15, "output": 8}, "stopReason": "stop",
            }}

        with patch.dict("os.environ", {"TERM": "xterm-256color"}):
            console = Console(file=output, force_terminal=True, legacy_windows=False, width=76)
            terminal = Terminal(console=console)
            terminal.welcome("fake", "fake-scripted", "example-workspace")
            terminal.render(events(), "fake", "fake-scripted")
        rendered = output.getvalue()
        self.assertIn("Kite", rendered)
        self.assertIn("example-workspace", rendered)
        self.assertIn("bash  exit 7", rendered)
        self.assertIn("Error", rendered)
        self.assertIn("(exit 7)", rendered)
        self.assertIn("... 2 more lines", rendered)
        self.assertIn("The command failed.", rendered)
        self.assertGreaterEqual(sum(frame in rendered for frame in SPARKLES), 2)
        self.assertIn("\x1b[?25h", rendered)

    def test_plain_output_for_pipes_and_plain_flag_has_no_ansi(self):
        for plain, force_terminal in ((True, True), (False, False)):
            with self.subTest(plain=plain, force_terminal=force_terminal):
                output = io.StringIO()
                with redirect_stdout(output), patch.dict("os.environ", {"TERM": "xterm-256color"}):
                    terminal = Terminal(plain=plain, console=Console(file=output, force_terminal=force_terminal))
                    terminal.welcome("fake", "fake-scripted", "workspace")
                    terminal.render(iter([{"type": "text", "delta": "Answer"}]), "fake", "fake-scripted")
                self.assertIn("Kite | fake / fake-scripted", output.getvalue())
                self.assertIn("Answer", output.getvalue())
                self.assertNotIn("\x1b", output.getvalue())
                self.assertNotIn("Flying", output.getvalue())

    def test_ascii_mascot_and_status_for_limited_terminal(self):
        class AsciiOutput(io.StringIO):
            encoding = "ascii"

        output = AsciiOutput()
        with patch.dict("os.environ", {"TERM": "xterm-256color"}):
            console = Console(file=output, force_terminal=True, legacy_windows=False, width=76)
            terminal = Terminal(console=console)
            terminal.welcome("fake", "fake-scripted", "workspace")
            terminal.render(iter([{"type": "text", "delta": "Answer"}]), "fake", "fake-scripted")
        self.assertFalse(terminal.unicode)
        self.assertTrue(output.getvalue().isascii())
        self.assertIn("o_o", output.getvalue())
        self.assertIn("Flying...", output.getvalue())
