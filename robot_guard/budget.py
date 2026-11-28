"""Spend cap for live Claude calls on an API key.

Every ``claude -p`` call gets ``--max-budget-usd`` set to what is left of the
cap, and its reported cost is added to a ledger outside the repo. When the
ledger reaches the cap, no new call starts.

    ROBOT_GUARD_BUDGET_USD   the cap, default 50
    ROBOT_GUARD_LEDGER       the ledger file, default ~/.robot-guard/spend.jsonl

Claude Code on a subscription reports a cost too; it is counted the same way,
so the cap is conservative there.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

PER_CALL_MAX = 5.0  # no single call may spend more than this
MIN_TO_START = 0.25  # below this, refuse rather than start a call that gets cut off


class BudgetExceeded(RuntimeError):
    pass


def cap() -> float:
    return float(os.environ.get("ROBOT_GUARD_BUDGET_USD", "50"))


def ledger() -> Path:
    return Path(os.environ.get("ROBOT_GUARD_LEDGER", Path.home() / ".robot-guard" / "spend.jsonl"))


def spent() -> float:
    p = ledger()
    if not p.exists():
        return 0.0
    total = 0.0
    for line in p.read_text().splitlines():
        try:
            total += float(json.loads(line).get("usd") or 0.0)
        except (ValueError, json.JSONDecodeError):
            continue
    return total


def allowance() -> float:
    """Dollars the next call may spend. Raises when the cap is reached."""
    left = cap() - spent()
    if left < MIN_TO_START:
        raise BudgetExceeded(f"spend cap reached: ${spent():.2f} of ${cap():.2f} in {ledger()}")
    return round(min(left, PER_CALL_MAX), 2)


def budget_args() -> list[str]:
    return ["--max-budget-usd", f"{allowance():.2f}"]


def record(usd: float | None, what: str) -> None:
    p = ledger()
    p.parent.mkdir(parents=True, exist_ok=True)
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "usd": float(usd or 0.0), "what": what,
           "total": round(spent() + float(usd or 0.0), 4), "cap": cap()}
    with p.open("a") as f:
        f.write(json.dumps(row) + "\n")
