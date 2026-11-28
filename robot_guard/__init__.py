"""robot-guard: a plain-language safety layer and black box between Claude and a robot arm."""

USAGE = """robot-guard: Claude plans. Plain code decides. A black box explains every decision.

  uv run python scripts/demo.py --no-viewer        scripted demo in simulation
  uv run python scripts/run_task.py "<task>"       Claude Code drives the arm via MCP
  uv run python scripts/eval_fuzz.py --episodes N  fuzz the guard, no model
  uv run pytest -q                                 tests
"""


def main() -> None:
    """Entry point of the `robot-guard` console script: print how to run things."""
    print(USAGE, end="")
