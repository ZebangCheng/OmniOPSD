# Repository Guidelines

## Project Structure & Module Organization
- Core package code lives under `swift/`. Key areas include `swift/llm/` for data, model, and training entrypoints, and `swift/trainers/` for trainer implementations and argument classes.
- End-user examples and runnable recipes are under `examples/`; use them as the source of truth for CLI patterns.
- Documentation sources live in `docs/`; top-level project docs are in `README.md`, `README_CN.md`, `CONTRIBUTING.md`, and `CLAUDE.md`.
- Tests live in `tests/`, with the custom runner in `tests/run.py`.
- Treat `build/`, `output/`, `result/`, `wandb/`, and `ms_swift.egg-info/` as generated artifacts unless the task is explicitly about packaging or experiment outputs.

## Build, Test, and Development Commands
- Install from source: `pip install -e .`
- Install test extras when needed: `pip install -r requirements/tests.txt`
- Run lint entrypoint: `make linter`
- Run repository test entrypoint: `make test`
- Run the Python test runner directly: `python tests/run.py`
- Build docs: `make docs`
- Build distributions: `python setup.py sdist bdist_wheel`
- Typical RLHF entrypoint: `swift rlhf --help`

## Coding Style & Naming Conventions
- Python uses 4-space indentation and a 120-column limit; `setup.cfg` configures `flake8`, `isort`, and `yapf`.
- Follow existing naming conventions: `snake_case` for functions/variables/modules, `PascalCase` for classes, and descriptive CLI argument names.
- Keep new trainer and argument wiring aligned across `swift/trainers/__init__.py`, `swift/trainers/trainer_factory.py`, and the concrete trainer modules.
- Prefer minimal, targeted edits. This repository has broad surface area across training, inference, evaluation, and deployment, so avoid opportunistic refactors.

## Testing Guidelines
- Put new tests under `tests/` and follow the existing `test_*.py` naming pattern.
- For targeted verification, run the smallest relevant slice first instead of the full suite.
- For trainer changes, verify both import/registration paths and at least one runnable CLI or example path.
- If the change touches OPSD integration, verify the relevant code paths in:
  - `swift/trainers/rlhf_trainer/opsd_trainer.py`
  - `swift/trainers/rlhf_arguments.py`
  - `swift/trainers/trainer_factory.py`

## Commit & Pull Request Guidelines
- Recent history uses short imperative subjects such as `bump version` and `fix qwen-omni aligner all-linear`.
- Keep commit titles concise and scoped when possible, for example `fix opsd trainer registration`.
- PRs should state what changed, why it changed, and how it was verified. Include exact commands for tests or smoke checks.

## Repository-Specific Notes
- OPSD-related local work already exists in this checkout. Before touching it, review:
  - `OPSD_IMPLEMENTATION.md`
  - `OPSD_WORK_SUMMARY.md`
  - `examples/train/opsd_example.py`
  - `swift/trainers/rlhf_trainer/opsd_trainer.py`
- Do not hardcode machine-specific paths, tokens, or cluster settings into reusable code or examples.
- Prefer updating docs/examples together when adding a new training mode or CLI flag.
