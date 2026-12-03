import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NotRequired, TypedDict

from ..credentials import Redactor
from .reports import load_run, summarize_trials
from .runner import RunResult, score, scores_by_task


class Attempt(TypedDict):
    round: int
    accepted: bool
    what: str
    rationale: str
    predicted: list[str]
    fixed: list[str]
    missed: list[str]
    regressions: list[str]
    provider: str
    model: str
    note: NotRequired[str]
    task_suite: str
    passed: int
    total: int
    expected: NotRequired[str]
    observed: NotRequired[str]
    repeats: NotRequired[int]
    pass_rates: NotRequired[dict]
    trace_files: NotRequired[dict[str, list[str]]]


class Problem(TypedDict):
    id: str
    name: str
    opened_round: int
    attempts: list[Attempt]


class Memory(TypedDict):
    next_id: int
    problems: list[Problem]


def compare_attempt(
    baseline: list[RunResult],
    candidate: list[RunResult],
    *,
    round_number: int,
    accepted: bool,
    edit: str,
    rationale: str,
    predicted: list[str],
) -> Attempt:
    """Compare matched evolve trials. A fix reaches a full pass rate."""
    def trial_keys(results: list[RunResult], setting: str) -> set[tuple[str, int]]:
        if not results or any(
            result.split != "evolve" or result.setting != setting or result.error is not None
            for result in results
        ):
            raise ValueError(f"Expected completed evolve trials for the {setting} setting")
        keys = {(result.task, result.trial) for result in results}
        if len(keys) != len(results):
            raise ValueError(f"Duplicate trials for the {setting} setting")
        return keys

    if trial_keys(baseline, "legacy") != trial_keys(candidate, "fixed"):
        raise ValueError("Baseline and candidate must have the same tasks and trial numbers")
    if len({(run.provider, run.model, run.suite) for run in (*baseline, *candidate)}) != 1:
        raise ValueError("Baseline and candidate must share the provider, model, and task suite")

    before, after = scores_by_task(baseline), scores_by_task(candidate)
    if not set(predicted) <= before.keys():
        raise ValueError("Predictions must refer to tasks in the evolve set")
    fixed = [task for task in before if before[task].rate < 1 and after[task].rate == 1]
    regressions = [task for task in before if after[task].rate < before[task].rate]
    candidate_score = score(candidate)
    attempt: Attempt = {
        "round": round_number,
        "accepted": accepted,
        "what": edit,
        "rationale": rationale,
        "predicted": predicted,
        "fixed": fixed,
        "missed": [task for task in predicted if task not in fixed],
        "regressions": regressions,
        "provider": candidate[0].provider,
        "model": candidate[0].model,
        "task_suite": candidate[0].suite,
        "passed": candidate_score.passed,
        "total": candidate_score.total,
    }
    if attempt["provider"] == "fake":
        attempt["note"] = (
            "Scripted fake-provider results validate the evaluation pipeline only. "
            "No live model was evaluated."
        )
    return attempt


def record_run_comparison(
    path: Path, problem_name: str, legacy: Path, fixed: Path, *,
    edit: str, expected: str, observed: str,
) -> str:
    reports = {"legacy": load_run(legacy), "fixed": load_run(fixed)}
    trials = {
        setting: [result for result in report.results if result.split == "evolve"]
        for setting, report in reports.items()
    }
    attempt = compare_attempt(
        trials["legacy"], trials["fixed"], round_number=1, accepted=True,
        edit=edit, rationale=expected, predicted=[],
    )
    repeat_counts = {result.total for result in scores_by_task(trials["legacy"]).values()}
    if len(repeat_counts) != 1:
        raise ValueError("Each evolve task must have the same number of repeats")
    working_dir = Path.cwd()
    trace_files = {}
    for setting, report in reports.items():
        paths = [file.resolve() for file, result in zip(report.files, report.results, strict=True)
                 if result.split == "evolve"]
        trace_files[setting] = [
            (file.relative_to(working_dir) if file.is_relative_to(working_dir) else file).as_posix()
            for file in paths
        ]
    attempt.update(
        expected=expected,
        observed=observed,
        repeats=repeat_counts.pop(),
        pass_rates={setting: summarize_trials(results) for setting, results in trials.items()},
        trace_files=trace_files,
    )
    return append_attempt(path, problem_name, attempt, auto_round=True)


def append_attempt(
    path: Path, problem_name: str, attempt: Attempt, *, auto_round: bool = False
) -> str:
    """Append under an exact problem name and return its stable ID."""
    redactor = Redactor()
    name = redactor.text(problem_name.strip())
    if not name:
        raise ValueError("Problem name must not be empty")
    if not attempt["accepted"]:
        raise ValueError("SIM records only selected attempts")

    lock = path.with_suffix(path.suffix + ".lock")
    temporary = None
    lock.touch(exist_ok=False)
    try:
        if path.exists():
            memory: Memory = json.loads(path.read_text(encoding="utf-8"))
        else:
            memory = {"next_id": 1, "problems": []}

        problem = next((entry for entry in memory["problems"] if entry["name"] == name), None)
        if auto_round:
            round_number = max((item["round"] for item in problem["attempts"]), default=0) if problem else 0
            attempt = {**attempt, "round": round_number + 1}
        if problem is None:
            problem = {
                "id": f"P{memory['next_id']}",
                "name": name,
                "opened_round": attempt["round"],
                "attempts": [],
            }
            memory["next_id"] += 1
            memory["problems"].append(problem)
        problem["attempts"].append(redactor.data(attempt))
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
        ) as file:
            temporary = Path(file.name)
            json.dump(memory, file, indent=2, ensure_ascii=False)
            file.write("\n")
        temporary.replace(path)
        return problem["id"]
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        lock.unlink()
