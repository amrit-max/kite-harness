import argparse
import sys
from pathlib import Path

from ..credentials import Redactor
from ..main import load_project_env
from ..providers import PROVIDER_NAMES, get_provider
from .runner import SPLITS, distinct_splits, load_suite, run_suite, score, scores_by_task, scripted_provider
from .sim import record_run_comparison


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m kite.evals")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Score the harness on fixture tasks")
    run.add_argument("--setting", choices=("legacy", "fixed"), default="fixed")
    run.add_argument("--provider", choices=PROVIDER_NAMES, default="fake")
    run.add_argument("--model", help="Override the provider's default model")
    run.add_argument("--repeats", type=int, default=3)
    run.add_argument("--set", choices=("all", *SPLITS), default="all", dest="split")
    run.add_argument("--output-dir", type=Path, default=Path(".mypi") / "evals")
    sim = commands.add_parser("sim-add", help="Append a comparison of saved evolve trials to SIM")
    sim.add_argument("legacy", type=Path, help="Legacy run folder")
    sim.add_argument("fixed", type=Path, help="Fixed run folder")
    sim.add_argument("--problem", required=True, help="Problem name as it appears in SIM")
    sim.add_argument("--edit", required=True, help="Change tested")
    sim.add_argument("--expected", required=True, help="Expected outcome")
    sim.add_argument("--observed", required=True, help="Observed outcome")
    sim.add_argument("--sim", type=Path, default=Path("sim.json"), help="SIM JSON file")
    args = parser.parse_args(argv)
    if args.command == "sim-add":
        try:
            problem_id = record_run_comparison(
                args.sim, args.problem, args.legacy, args.fixed,
                edit=args.edit, expected=args.expected, observed=args.observed,
            )
        except (OSError, ValueError, TypeError) as error:
            print(f"kite.evals: {Redactor().text(str(error))}", file=sys.stderr)
            return 1
        print(f"Appended an attempt to {problem_id} in {args.sim}")
        return 0
    if args.repeats < 1:
        run.error("--repeats must be at least 1")

    provider_factory = scripted_provider
    try:
        if args.provider != "fake":
            load_project_env()
            provider = get_provider(args.provider)

            def provider_factory(_task):
                return provider

        batch, results = run_suite(
            load_suite(), args.setting, args.output_dir,
            repeats=args.repeats,
            splits=SPLITS if args.split == "all" else (args.split,),
            provider_factory=provider_factory,
            model=args.model,
        )
    except Exception as error:
        print(f"kite.evals: {Redactor().text(str(error))}", file=sys.stderr)
        return 1

    for split, trials in distinct_splits(results).items():
        print(f"{split}  {score(trials)}")
        for task, task_score in scores_by_task(trials).items():
            print(f"  {task}  {task_score}")
    print(f"Results saved to {batch}")
    errors = sum(result.error is not None for result in results)
    if errors:
        print(f"{errors} trial(s) ended with an execution error. See the saved results.", file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
