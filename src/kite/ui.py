import re
import sys
from collections.abc import Iterator
from time import monotonic

from rich import box
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .agent import AgentEvent, ToolCall, ToolEnd


FACES = {
    "idle": ("•‿•", "o_o"),
    "working": ("•ᴗ•", "o.o"),
    "success": ("^‿^", "^_^"),
    "error": ("×_×", "x_x"),
}
FACE_COLORS = {"idle": "magenta", "working": "yellow", "success": "green", "error": "red"}
SPARKLES = ("✦", "✧", "✷", "✶", "✹")
VERBS = ("Flying...", "Catching wind...", "Riding the breeze...")


class Flight:
    def __init__(self, unicode: bool, started: float, tool: ToolCall | None) -> None:
        self.unicode = unicode
        self.started = started
        self.tool = tool

    def __rich__(self) -> Text:
        elapsed = monotonic() - self.started
        frames = SPARKLES if self.unicode else ("|", "/", "-", "\\")
        sparkle = frames[int(elapsed * 10) % len(frames)]
        verb = VERBS[int(elapsed / 1.4) % len(VERBS)]
        overflow = "ellipsis" if self.unicode else "crop"
        status = Text(f"{sparkle}  ", "bold yellow", no_wrap=True, overflow=overflow)
        status.append(FACES["working"][0 if self.unicode else 1], "magenta")
        status.append(f"  {verb}", "bold cyan")
        status.append(f"  {elapsed:.1f}s", "dim")
        if self.tool is not None:
            status.append(f"  |  {tool_label(self.tool)}", "dim")
        return status


def tool_label(call: ToolCall) -> str:
    for name in ("command", "path", "pattern"):
        value = call["arguments"].get(name)
        if isinstance(value, str) and value.strip():
            display = value.replace("\r", "\\r").replace("\n", "\\n")
            if len(display) > 120:
                display = display[:117] + "..."
            return f"{call['name']}  {display}"
    return call["name"]


class Terminal:
    def __init__(self, *, plain: bool = False, console: Console | None = None) -> None:
        self.console = console if console is not None else Console()
        self.styled = not plain and self.console.is_terminal and not self.console.is_dumb_terminal
        self.unicode = not self.console.legacy_windows and self.supports_glyphs()
        self.state = "idle"

    def supports_glyphs(self) -> bool:
        glyphs = "╱╲╰∿✓×" + "".join(SPARKLES) + "".join(face[0] for face in FACES.values())
        try:
            glyphs.encode(self.console.encoding)
        except UnicodeEncodeError:
            return False
        return True

    def welcome(self, provider: str, model: str, folder: str) -> None:
        if not self.styled:
            print(f"Kite | {provider} / {model}\n{folder}\n/exit to quit | Ctrl+C to interrupt")
            return
        face = FACES["idle"][0 if self.unicode else 1]
        if self.unicode:
            art = f"  ╱╲\n ╱  ╲\n╱ {face}╲\n╲    ╱\n ╲  ╱\n  ╲╱\n   ╰∿"
        else:
            art = f"  /\\\n /  \\\n/ {face}\\\n\\    /\n \\  /\n  \\/\n   ~~"
        details = Text("Kite\n", "bold yellow")
        details.append(f"{provider} / {model}\n", "bold cyan")
        details.append(f"{folder}\n\n")
        details.append("/exit", "bold magenta")
        details.append(" to quit   ")
        details.append("Ctrl+C", "bold magenta")
        details.append(" to interrupt")
        layout = Table.grid(padding=(0, 2))
        layout.add_row(Text(art, "bold cyan"), details)
        self.console.print(Panel(layout, box=box.ROUNDED if self.unicode else box.ASCII,
                                 border_style="magenta", expand=False))

    def prompt(self) -> str:
        if not self.styled:
            return input("\nkite > ")
        face = FACES[self.state][0 if self.unicode else 1]
        prompt = Text("\n")
        prompt.append(f"{face}  ", FACE_COLORS[self.state])
        prompt.append("kite > ", "bold cyan")
        return self.console.input(prompt)

    def error(self, message: str) -> None:
        self.state = "error"
        if self.styled:
            face = FACES["error"][0 if self.unicode else 1]
            Console(stderr=True).print(Text(f"{face}  {message}", style="bold red"))
        else:
            print(message, file=sys.stderr)

    def render(self, events: Iterator[AgentEvent], provider: str, model: str) -> None:
        if not self.styled:
            render_plain(events, provider, model)
            return

        started = monotonic()
        streaming = False
        self.state = "working"
        with Live(Flight(self.unicode, started, None), console=self.console, refresh_per_second=12,
                  transient=True, redirect_stdout=False, redirect_stderr=False) as live:
            try:
                for event in events:
                    if event["type"] == "text":
                        if not streaming:
                            live.stop()
                            streaming = True
                        self.console.print(Text(event["delta"]), end="", soft_wrap=True)
                    elif event["type"] == "tool_start":
                        live.update(Flight(self.unicode, started, event["call"]), refresh=live.is_started)
                        live.start(refresh=True)
                    elif event["type"] == "tool_end":
                        live.stop()
                        self.render_tool(event)
                        live.update(Flight(self.unicode, started, None))
                        live.start(refresh=True)
                    elif event["type"] == "turn_end":
                        live.stop()
                        if streaming:
                            self.console.line()
                            streaming = False
            finally:
                if streaming:
                    self.console.line()
        self.state = "success"

    def render_tool(self, event: ToolEnd) -> None:
        failed = event["isError"]
        status = "Error" if failed else "Done"
        color = "red" if failed else "green"
        icon = ("×" if failed else "✓") if self.unicode else ("!" if failed else "+")
        call = event["call"]
        result = Text(f"  |  {status}", f"bold {color}")
        if call["name"] == "bash":
            exit_code = re.search(r"\[exit code: ([^\]\r\n]+)\]\s*\Z", event["result"])
            if exit_code:
                result.append(f" (exit {exit_code[1]})", color)
        line = Text(f"{icon}  ", style=f"bold {color}")
        label = Text(tool_label(call))
        overflow = "ellipsis" if self.unicode else "crop"
        label.truncate(max(1, self.console.width - line.cell_len - result.cell_len), overflow=overflow)
        line.append(label)
        line.append(result)
        line.no_wrap = True
        line.overflow = overflow
        self.console.print(line)

        lines = event["result"].strip().splitlines()
        for output in lines[:4]:
            preview = output if len(output) <= 180 else output[:177] + "..."
            self.console.print(Text(f"   {preview}", "dim"))
        if len(lines) > 4:
            self.console.print(Text(f"   ... {len(lines) - 4} more lines", "dim"))


def render_plain(events: Iterator[AgentEvent], provider: str, model: str) -> None:
    for event in events:
        if event["type"] == "text":
            print(event["delta"], end="", flush=True)
        elif event["type"] == "tool_start":
            print(f"\n {event['call']['name']}", flush=True)
        elif event["type"] == "tool_end":
            result = event["result"]
            lines = result.count("\n") + 1
            print(f"\n {result if event['isError'] else lines}", flush=True)
        elif event["type"] == "turn_end":
            message = event["message"]
            usage = message["usage"]
            print(f"\n\n  {provider} ... {model} ... {usage['input']} ... "
                  f"{usage['output']} ... {message['stopReason']}", flush=True)
