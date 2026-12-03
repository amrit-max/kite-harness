import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from .agent import Message, run_agent
from .credentials import Redactor
from .providers import PROVIDER_MODELS, PROVIDER_NAMES, get_provider
from .tools import build_tools
from .ui import Terminal


def load_project_env() -> None:
    source_dir = Path(__file__).resolve().parent.parent
    if source_dir.name == "src":
        load_dotenv(source_dir.parent / ".env")


def run_turn(
    provider_name: str, model: str, messages: list[Message], redactor: Redactor, terminal: Terminal,
) -> None:
    provider = get_provider(provider_name)
    try:
        events = run_agent(provider, messages, build_tools(), model=model)
        terminal.render(events, provider.name, redactor.text(model))
    finally:
        client = getattr(provider, "client", None)
        if client is not None:
            client.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kite")
    parser.add_argument("-p", "--prompt", help="Run one prompt and exit. Omit to start a chat.")
    parser.add_argument("--provider", choices=PROVIDER_NAMES,
                        help="Defaults to Groq when its key is configured, or Anthropic otherwise")
    parser.add_argument("--model", help="Override the provider's default model")
    parser.add_argument("--plain", action="store_true", help="Use plain output without colors or animation")
    args = parser.parse_args(argv)
    if args.prompt is not None and not args.prompt.strip():
        parser.error("--prompt must not be empty")

    if args.provider != "fake":
        load_project_env()
    provider = args.provider or ("groq" if os.environ.get("GROQ_API_KEY", "").strip() else "anthropic")
    model = args.model or PROVIDER_MODELS[provider]
    redactor = Redactor()
    history: list[Message] = []
    interactive = args.prompt is None
    terminal = Terminal(plain=args.plain or (interactive and not sys.stdin.isatty()))
    if interactive:
        terminal.welcome(provider, redactor.text(model), redactor.text(str(Path.cwd())))
    while True:
        try:
            prompt = terminal.prompt().strip() if interactive else args.prompt
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not prompt:
            continue
        if interactive and prompt == "/exit":
            return 0

        messages: list[Message] = [*history, {"role": "user", "content": prompt}]
        try:
            run_turn(provider, model, messages, redactor, terminal)
        except KeyboardInterrupt:
            terminal.error("Interrupted.")
            if not interactive:
                return 130
        except Exception as error:
            terminal.error(f"kite: {redactor.text(str(error))}")
            if not interactive:
                return 1
        else:
            history = messages
            if not interactive:
                return 0


if __name__ == "__main__":
    raise SystemExit(main())
