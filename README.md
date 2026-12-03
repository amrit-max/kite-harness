# Kite

Kite is an AI assistant for your terminal. Start it in a project folder to ask questions about the code, make edits, or run shell commands. It supports interactive chat, single prompts, and a scripted mode you can try without an account.

## Install

You need **Python 3.11 or newer** and **Git**. For shell commands, Kite uses Bash on macOS and Linux and prefers **Git Bash** on Windows.

```sh
git clone https://github.com/amrit-max/kite-harness.git
cd kite-harness
python -m venv .venv
```

Activate the virtual environment for your shell.

| Shell | Command |
| --- | --- |
| Windows PowerShell | ` .\.venv\Scripts\Activate.ps1 ` |
| macOS or Linux (Bash or Zsh) | `source .venv/bin/activate` |

Then install Kite and try it offline.

```sh
python -m pip install -e .
kite --plain --provider fake -p "List the files in this folder"
```

If your system uses `python3` for Python 3, use that command to create the virtual environment. If `kite` is missing after installation, check that the environment is active or run `python -m kite.main --help` with that environment's Python.

## Connect a model

Set the corresponding environment variable in the terminal that runs Kite. With an editable install, you can also put it in the clone's `.env` file, which Git ignores. Keep credentials out of prompts and commits.

| Provider option | Environment variable |
| --- | --- |
| `--provider groq` | `GROQ_API_KEY` |
| `--provider anthropic` | `ANTHROPIC_API_KEY` |
| `--provider anthropic-openai` | `ANTHROPIC_API_KEY` |
| `--provider fake` | No key required |

Open a terminal in the folder where you want Kite to work. For an interactive session, run `kite`, enter your prompt, then ask follow-up questions. Type `/exit` to quit or press Ctrl+C to interrupt a run. If a Groq key is configured, Kite selects Groq by default. Use `--provider` to choose explicitly and `--model` with a model ID to override that provider's default.

```sh
kite --provider groq
kite --provider groq -p "Find the test command for this repo and run it."
```

Kite gives the selected model file and Bash tools. Live providers receive your prompts and the tool results used to complete them. Use `--plain` for output without terminal styling or animation.

## Local website

Run this from the Kite checkout.

```sh
python -m kite.web
```

Open the [Kite guide](http://127.0.0.1:8000/) or the [Results page](http://127.0.0.1:8000/results). Results reads benchmark runs and the SIM file from the directory where the server was started.

## Evaluate a harness change

Run both settings with the same provider, model, and repeat count. These commands use scripted replies and real local tools.

```sh
python -m kite.evals run --setting legacy --provider fake --set evolve --repeats 3
python -m kite.evals run --setting fixed --provider fake --set evolve --repeats 3
```

Both modes preserve Bash output. Fixed mode marks failed commands as errors internally. The provider adapter determines whether the model receives that flag. Each run prints pass rates and saves one JSON file per trial under `.mypi/evals/`. Use `--set held-out` for a final check once you've finished tuning.

**Self-Improvement Memory (SIM)** keeps a record of what you tried, what you expected, and what happened. Pass the two run folders printed by the evaluator to `sim-add`. Reuse the same problem name to add another attempt under it.

```sh
python -m kite.evals sim-add ".mypi/evals/LEGACY_RUN" ".mypi/evals/FIXED_RUN" --problem "Failed Bash commands are reported as successful tool calls" --edit "Mark failed commands as errors" --expected "Higher pass rates" --observed "Both settings passed the same tasks"
```

## Develop and test

The Python package is in `src/kite/`, with evaluator code in `src/kite/evals/` and the web app in `src/kite/web/`. Tests run offline with scripted providers or mocked API responses.

```sh
python -m unittest discover -s tests -v
```

## Credits

Kite's Python implementation started as a port of [stream-mypi](https://github.com/mr-raj12/stream-mypi) by Mrityunjay Raj.
