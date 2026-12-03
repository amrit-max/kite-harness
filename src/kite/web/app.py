import json
from importlib.metadata import metadata
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..credentials import Redactor
from ..evals.reports import load_run, summarize_trials
from ..evals.runner import distinct_splits


STATIC = Path(__file__).with_name("static")


def create_app(root: Path | None = None) -> FastAPI:
    workspace = (root or Path.cwd()).resolve()
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def landing_page() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/results", include_in_schema=False)
    def results_page() -> FileResponse:
        return FileResponse(STATIC / "results.html")

    @app.get("/README.md", include_in_schema=False)
    def readme() -> PlainTextResponse:
        source_dir = STATIC.resolve().parents[2]
        if source_dir.name == "src":
            return PlainTextResponse((source_dir.parent / "README.md").read_text(encoding="utf-8"))
        return PlainTextResponse(metadata("kite").get_payload())

    @app.get("/api/results")
    def results() -> dict:
        runs = []
        unreadable = 0
        folders = (workspace / ".mypi" / "evals").glob("*/")
        for folder in sorted(folders, key=lambda path: path.stat().st_mtime, reverse=True):
            try:
                saved = load_run(folder)
            except (OSError, ValueError, TypeError):
                unreadable += 1
                continue
            example = saved.results[0]
            runs.append({
                "id": folder.name,
                "suite": example.suite,
                "setting": example.setting,
                "provider": example.provider,
                "model": example.model,
                "errors": sum(result.error is not None for result in saved.results),
                "sets": {split: summarize_trials(trials)
                         for split, trials in distinct_splits(saved.results).items()},
            })
        return Redactor().data({"runs": runs, "unreadable": unreadable})

    @app.get("/api/sim")
    def memory() -> dict:
        path = workspace / "sim.json"
        try:
            return Redactor().data(json.loads(path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            return {"problems": []}
        except (OSError, ValueError) as error:
            raise HTTPException(status_code=500, detail="Could not read SIM.") from error

    return app
