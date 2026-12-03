import json
from dataclasses import dataclass
from pathlib import Path

from .runner import RunResult, Score, score, scores_by_task


@dataclass(frozen=True)
class SavedRun:
    files: list[Path]
    results: list[RunResult]


def load_run(folder: Path) -> SavedRun:
    files = sorted(folder.glob("*.json"))
    if not files:
        raise ValueError(f"No trial reports in {folder}")
    results = [RunResult(**json.loads(path.read_text(encoding="utf-8"))) for path in files]
    if len({(run.suite, run.provider, run.model, run.setting) for run in results}) != 1:
        raise ValueError(f"Trials in {folder} must belong to a single benchmark run")
    return SavedRun(files, results)


def score_data(result: Score) -> dict[str, int | float]:
    return {"passed": result.passed, "total": result.total, "rate": result.rate}


def summarize_trials(results: list[RunResult]) -> dict:
    return {
        "overall": score_data(score(results)),
        "tasks": {task: score_data(result) for task, result in scores_by_task(results).items()},
    }
