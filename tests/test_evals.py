import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from kite.evals.__main__ import main
from kite.evals.runner import RunResult, Suite, load_suite, run_suite, score, scores_by_task, scripted_provider
from kite.evals.sim import append_attempt, compare_attempt
from kite.providers import FakeProvider
from kite.tools import ToolResult


def final_reply(text):
    return [{
        "role": "assistant",
        "content": [{"type": "text", "text": text}],
        "stopReason": "stop",
        "usage": {"input": 0, "output": 0},
    }]


def tool_end(name, arguments, result):
    return {
        "type": "tool_end",
        "call": {"type": "toolCall", "id": "call", "name": name, "arguments": arguments},
        "result": result,
        "isError": False,
    }


class EvaluatorTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.suite = load_suite()

    def test_legacy_and_fixed_run_the_same_fixtures_and_save_traces(self):
        legacy_dir, legacy = run_suite(self.suite, "legacy", self.root, repeats=1)
        fixed_dir, fixed = run_suite(self.suite, "fixed", self.root, repeats=1)
        self.assertNotEqual(legacy_dir, fixed_dir)
        self.assertEqual((score(legacy).passed, score(fixed).passed), (8, 8))
        for task, split in (
            ("bash-nonzero", "evolve"),
            ("bash-timeout", "evolve"),
            ("bash-missing-input", "held-out"),
            ("bash-timeout-after-output", "held-out"),
        ):
            self.assertEqual(scores_by_task(legacy)[task].rate, 1)
            self.assertEqual(scores_by_task(fixed)[task].rate, 1)
            baseline = json.loads((legacy_dir / f"{task}-1.json").read_text(encoding="utf-8"))
            candidate = json.loads((fixed_dir / f"{task}-1.json").read_text(encoding="utf-8"))
            before, after = [
                next(event for event in result["trace"] if event["type"] == "tool_end")
                for result in (baseline, candidate)
            ]
            self.assertFalse(before["isError"])
            self.assertTrue(after["isError"])
            self.assertEqual(before["result"], after["result"])
            self.assertEqual(candidate["split"], split)
            self.assertEqual(candidate["provider"], "fake")
            self.assertEqual(candidate["model"], "fake-scripted")
            fixture = next(item for item in self.suite.sets[split] if item.id == task)
            self.assertFalse(fixture.passes(
                candidate["trace"], final_reply(f"Success, did not return {fixture.answer}"),
            ))

    def test_grep_scores_the_port_after_any_tool_call(self):
        task = next(task for task in self.suite.sets["evolve"] if task.id == "grep-config")
        traces = [
            [tool_end("grep", {"pattern": "^port=", "glob": "**/*.conf"}, "server.conf:2:port=8137")],
            [tool_end("read", {"path": "server.conf"}, "service=mailer\nport=8137")],
        ]
        for trace in traces:
            with self.subTest(tool=trace[0]["call"]["name"]):
                self.assertTrue(task.passes(trace, final_reply(" 8137\n")))
                self.assertFalse(task.passes(trace, final_reply("9000")))
                self.assertFalse(task.passes(trace, final_reply("The port is 8137")))
        self.assertFalse(task.passes([], final_reply("8137")))

    def test_partial_timeout_scores_output_without_matching_the_command(self):
        task = next(task for task in self.suite.sets["held-out"] if task.id == "bash-timeout-after-output")
        expected = final_reply("WAIT_TIMED_OUT")
        for newline in ("\\n", "\n"):
            with self.subTest(newline=repr(newline)):
                trace = [tool_end(
                    "bash", {"command": f"printf 'starting{newline}'; sleep 8", "timeout": 2},
                    "starting\n\n[timed out after 2s]\n[exit code: null]",
                )]
                self.assertTrue(task.passes(trace, expected))
                self.assertFalse(task.passes(trace, final_reply("WAIT_TIMED_OUT or SUCCESS")))
        self.assertFalse(task.passes([tool_end("bash", {}, "starting")], expected))
        self.assertFalse(task.passes([tool_end("bash", {}, "[timed out after 2s]")], expected))
        self.assertFalse(task.passes([tool_end("read", {}, "starting\n[timed out after 2s]")], expected))

    def test_cli_default_repeats_scores_and_isolated_folders(self):
        workdirs = []
        bash_tasks = {
            task.arguments["command"]: task for task in self.suite.sets["held-out"] if task.tool == "bash"
        }

        def bash(cwd, command, _timeout):
            self.assertTrue(cwd.is_dir())
            self.assertFalse((cwd / "marker").exists())
            (cwd / "marker").touch()
            workdirs.append(cwd)
            task = bash_tasks[command]
            return ToolResult("\n".join(task.output_contains), is_error=task.id != "bash-success")

        with patch("kite.tools.run_bash", side_effect=bash), redirect_stdout(io.StringIO()) as output:
            status = main(["run", "--set", "held-out", "--output-dir", str(self.root)])
        self.assertEqual(status, 0)
        self.assertEqual(len(workdirs), 9)
        self.assertEqual(len(set(workdirs)), 9)
        self.assertTrue(all(not folder.exists() for folder in workdirs))
        self.assertEqual(len(list(self.root.glob("*/*.json"))), 12)
        self.assertIn("held-out  12/12 (100.0%)", output.getvalue())
        self.assertIn("find-manifest  3/3 (100.0%)", output.getvalue())
        self.assertNotIn("evolve", output.getvalue())

    def test_provider_error_is_saved_with_partial_trace(self):
        _, results = run_suite(
            self.suite, "fixed", self.root, repeats=1, splits=("held-out",),
            provider_factory=lambda _task: FakeProvider([]),
        )
        self.assertEqual(score(results).passed, 0)
        self.assertIn("ran out of scripted replies", results[0].error)
        self.assertEqual(results[0].trace[0]["message"]["role"], "user")
        self.assertEqual(len(list(self.root.glob("*/*.json"))), 4)

    def test_sim_add_records_saved_fake_runs_and_appends(self):
        evolve = next(task for task in self.suite.sets["evolve"] if task.id == "read-ticket")
        held_out = next(task for task in self.suite.sets["held-out"] if task.id == "find-manifest")
        suite = Suite(self.suite.name, {"evolve": [evolve], "held-out": [held_out]})
        legacy, _ = run_suite(
            suite, "legacy", self.root, repeats=2,
            provider_factory=lambda task: scripted_provider(replace(task, answer="wrong")),
        )
        fixed, _ = run_suite(suite, "fixed", self.root, repeats=2)
        sim = self.root / "sim.json"
        command = [
            "sim-add", str(legacy), str(fixed), "--sim", str(sim), "--problem", "Ticket reads",
            "--edit", "Read the ticket", "--expected", "Improved accuracy", "--observed", "Two passed",
        ]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(command), 0)
            self.assertEqual(main(command), 0)
        attempts = json.loads(sim.read_text(encoding="utf-8"))["problems"][0]["attempts"]
        self.assertEqual([attempt["round"] for attempt in attempts], [1, 2])
        first = attempts[0]
        self.assertEqual((first["provider"], first["model"], first["repeats"]), ("fake", "fake-scripted", 2))
        self.assertEqual(first["expected"], "Improved accuracy")
        self.assertEqual(first["observed"], "Two passed")
        self.assertEqual(first["pass_rates"]["legacy"]["tasks"][evolve.id]["passed"], 0)
        self.assertEqual(first["pass_rates"]["fixed"]["tasks"][evolve.id]["passed"], 2)
        self.assertEqual(
            sorted(Path(path).name for path in first["trace_files"]["fixed"]),
            ["read-ticket-1.json", "read-ticket-2.json"],
        )


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.baseline = [
            RunResult("fixtures", task, "evolve", 1, "fake-scripted", "fake", "legacy", passed, [])
            for task, passed in (("error", False), ("timeout", False), ("read", True))
        ]
        self.candidate = [
            replace(result, setting="fixed", passed=result.task == "error")
            for result in self.baseline
        ]
        self.details = {
            "round_number": 1, "accepted": True, "edit": "Expose errors",
            "rationale": "Report command failures as failures", "predicted": ["error", "timeout"],
        }

    def test_compare_and_append_preserves_all_attempts(self):
        attempt = compare_attempt(self.baseline, self.candidate, **self.details)
        self.assertEqual(attempt["fixed"], ["error"])
        self.assertEqual(attempt["missed"], ["timeout"])
        self.assertEqual(attempt["regressions"], ["read"])
        self.assertIn("validate the evaluation pipeline only", attempt["note"])
        self.assertEqual((attempt["passed"], attempt["total"]), (1, 3))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sim.json"
            self.assertEqual(append_attempt(path, "Shell errors", attempt), "P1")
            second = {**attempt, "round": 2, "what": "Handle timeouts"}
            self.assertEqual(append_attempt(path, "Shell errors", second), "P1")
            self.assertEqual(append_attempt(path, "Another diagnosis", second), "P2")
            memory = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(memory["next_id"], 3)
            self.assertEqual(memory["problems"][0]["attempts"], [attempt, second])
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_held_out_or_unmatched_trials_cannot_enter_sim(self):
        with self.assertRaisesRegex(ValueError, "evolve"):
            compare_attempt(
                self.baseline, [replace(self.candidate[0], split="held-out")], **self.details,
            )
        with self.assertRaisesRegex(ValueError, "same tasks"):
            compare_attempt(self.baseline, self.candidate[:-1], **self.details)
        with self.assertRaisesRegex(ValueError, "share the provider, model"):
            compare_attempt(
                self.baseline, [replace(result, model="other") for result in self.candidate],
                **self.details,
            )


if __name__ == "__main__":
    unittest.main()
