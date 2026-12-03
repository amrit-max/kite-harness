import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4

from ..agent import AgentEvent, Arguments, Message, Provider, run_agent
from ..credentials import Redactor
from ..providers import FakeProvider
from ..tools import build_tools


Setting = Literal["legacy", "fixed"]
Split = Literal["evolve", "held-out"]
SPLITS: tuple[Split, ...] = ("evolve", "held-out")


@dataclass(frozen=True)
class Task:
    id: str
    prompt: str
    tool: str
    arguments: Arguments
    answer: str
    tool_check: Literal["exact", "output", "any_call"] = "exact"
    output_contains: list[str] = field(default_factory=list)
    is_error: bool | None = None
    files: dict[str, str] = field(default_factory=dict)

    def passes(self, trace: list[AgentEvent], messages: list[Message]) -> bool:
        reply = messages[-1]
        if reply["role"] != "assistant" or reply["stopReason"] != "stop":
            return False
        answer = "".join(block["text"] for block in reply["content"] if block["type"] == "text")
        if answer.strip() != self.answer:
            return False
        if self.tool_check == "any_call":
            return any(event["type"] == "tool_end" for event in trace)
        return any(
            event["type"] == "tool_end"
            and event["call"]["name"] == self.tool
            and (
                self.tool_check == "output"
                or all(event["call"]["arguments"].get(key) == value for key, value in self.arguments.items())
            )
            and all(text in event["result"] for text in self.output_contains)
            and (self.is_error is None or event["isError"] == self.is_error)
            for event in trace
        )


@dataclass(frozen=True)
class Suite:
    name: str
    sets: dict[Split, list[Task]]


def load_suite() -> Suite:
    config = json.loads(Path(__file__).with_name("suite.json").read_text(encoding="utf-8"))
    sets = {split: [Task(**task) for task in config[split]] for split in SPLITS}
    return Suite(config["name"], sets)


def scripted_provider(task: Task) -> FakeProvider:
    # Replay the same model decisions under either setting. The tools still run.
    return FakeProvider([
        {
            "role": "assistant",
            "content": [{
                "type": "toolCall", "id": "fixture-call", "name": task.tool, "arguments": task.arguments,
            }],
            "usage": {"input": 0, "output": 0},
            "stopReason": "toolUse",
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": task.answer}],
            "usage": {"input": 0, "output": 0},
            "stopReason": "stop",
        },
    ])


@dataclass
class RunResult:
    suite: str
    task: str
    split: Split
    trial: int
    model: str
    provider: str
    setting: Setting
    passed: bool
    trace: list[AgentEvent]
    error: str | None = None


@dataclass(frozen=True)
class Score:
    passed: int
    total: int

    @property
    def rate(self) -> float:
        return self.passed / self.total

    def __str__(self) -> str:
        return f"{self.passed}/{self.total} ({self.rate:.1%})"


def scores_by_task(results: list[RunResult]) -> dict[str, Score]:
    groups: dict[str, list[RunResult]] = {}
    for result in results:
        groups.setdefault(result.task, []).append(result)
    return {task: score(trials) for task, trials in groups.items()}


def score(results: list[RunResult]) -> Score:
    return Score(sum(result.passed for result in results), len(results))


def distinct_splits(results: list[RunResult]) -> dict[Split, list[RunResult]]:
    return {
        split: trials for split in SPLITS
        if (trials := [result for result in results if result.split == split])
    }


def run_trial(
    suite: str,
    split: Split,
    task: Task,
    trial: int,
    provider: Provider,
    setting: Setting,
    model: str | None,
) -> RunResult:
    active_model = model if model is not None else provider.default_model
    messages: list[Message] = [{"role": "user", "content": task.prompt}]
    redactor = Redactor()
    trace: list[AgentEvent] = [{"type": "message", "message": redactor.data(messages[0])}]
    with TemporaryDirectory(prefix="mypi-fixture-") as directory:
        root = Path(directory)
        for relative, content in task.files.items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8", newline="\n")
        tools = build_tools(root, legacy_bash_errors=setting == "legacy")
        error = None
        try:
            for event in run_agent(provider, messages, tools, model=active_model):
                trace.append(event)
        except Exception as failure:
            error = redactor.text(str(failure)) or type(failure).__name__
        passed = error is None and task.passes(trace, messages)
    return RunResult(suite, task.id, split, trial, active_model, provider.name, setting, passed, trace, error)


def run_suite(
    suite: Suite,
    setting: Setting,
    output_dir: Path,
    *,
    repeats: int = 3,
    splits: tuple[Split, ...] = SPLITS,
    provider_factory: Callable[[Task], Provider] = scripted_provider,
    model: str | None = None,
) -> tuple[Path, list[RunResult]]:
    if repeats < 1:
        raise ValueError("Repeats must be at least 1")
    batch = output_dir / uuid4().hex
    batch.mkdir(parents=True)
    results = []
    for split in splits:
        for task in suite.sets[split]:
            for trial in range(1, repeats + 1):
                result = run_trial(suite.name, split, task, trial, provider_factory(task), setting, model)
                path = batch / f"{task.id}-{trial}.json"
                with path.open("x", encoding="utf-8") as file:
                    json.dump(Redactor().data(vars(result)), file, indent=2, ensure_ascii=False)
                    file.write("\n")
                results.append(result)
    return batch, results
