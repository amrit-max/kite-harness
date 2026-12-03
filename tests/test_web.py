import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from kite.evals.runner import Suite, load_suite, run_suite
from kite.evals.sim import record_run_comparison
from kite.web.app import create_app


class WebTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_landing_and_readme_are_served_without_chat(self):
        with TestClient(create_app(self.root), base_url="http://localhost") as client:
            landing = client.get("/")
            self.assertEqual(landing.status_code, 200)
            self.assertIn("<title>Kite", landing.text)
            self.assertIn("python -m pip install -e .", landing.text)
            self.assertIn('href="/results"', landing.text)
            self.assertIn('href="/README.md"', landing.text)
            readme = client.get("/README.md")
            self.assertEqual(readme.status_code, 200)
            self.assertTrue(readme.text.startswith("# Kite"))
            self.assertEqual(client.post("/api/chat", json={}).status_code, 404)

    def test_results_and_memory_show_saved_fake_runs(self):
        full = load_suite()
        read = next(task for task in full.sets["evolve"] if task.id == "read-ticket")
        find = next(task for task in full.sets["held-out"] if task.id == "find-manifest")
        suite = Suite(full.name, {"evolve": [read], "held-out": [find]})
        output = self.root / ".mypi" / "evals"
        legacy, _ = run_suite(suite, "legacy", output, repeats=1)
        fixed, _ = run_suite(suite, "fixed", output, repeats=1)
        record_run_comparison(
            self.root / "sim.json", "Ticket reads", legacy, fixed,
            edit="Read the file", expected="Correct team", observed="Both settings passed",
        )

        with TestClient(create_app(self.root), base_url="http://localhost") as client:
            runs = client.get("/api/results").json()["runs"]
            memory = client.get("/api/sim").json()
            self.assertIn("Evaluator runs", client.get("/results").text)
        self.assertEqual({run["setting"] for run in runs}, {"legacy", "fixed"})
        for run in runs:
            self.assertEqual(run["model"], "fake-scripted")
            self.assertEqual(run["sets"]["evolve"]["overall"]["rate"], 1)
            self.assertEqual(run["sets"]["held-out"]["tasks"][find.id]["passed"], 1)
        attempt = memory["problems"][0]["attempts"][0]
        self.assertEqual((attempt["expected"], attempt["observed"]), ("Correct team", "Both settings passed"))
        self.assertEqual(attempt["model"], "fake-scripted")
