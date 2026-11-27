#!/usr/bin/env python3
"""Run +1 interactive training step on the profile checkpoint and update README.md."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
STATE_PATH = ROOT / "data" / "training_state.json"
README_PATH = ROOT / "README.md"

START_MARKER = "<!-- TRAIN:START -->"
END_MARKER = "<!-- TRAIN:END -->"

# 8-level vertical bar blocks for clean monochrome ASCII sparkline
SPARK_CHARS = "▁▂▃▄▅▆▇█"


def sanitize_username(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9-]", "", raw.strip())
    return cleaned[:39] or "anonymous"


def next_loss(epoch: int, prev_loss: float, username: str) -> float:
    """Smooth asymptotic convergence with subtle deterministic per-visitor mini-batch jitter."""
    floor = 0.035
    decay = 0.915
    h = int(hashlib.sha256(f"{epoch}:{username}".encode("utf-8")).hexdigest()[:8], 16)
    # Deterministic jitter in [-0.008, +0.006] scaled by remaining distance to floor
    unit = (h / 0xFFFFFFFF) * 2.0 - 1.0
    gap = max(0.002, prev_loss - floor)
    updated = floor + gap * decay + unit * min(0.012, gap * 0.14)
    return round(max(floor, min(0.95, updated)), 4)


def render_sparkline(history: list[float], width: int = 16) -> str:
    vals = history[-width:]
    if not vals:
        return "▁"
    lo = min(0.03, min(vals))
    hi = max(0.90, max(vals))
    span = max(1e-6, hi - lo)
    out = []
    for v in vals:
        norm = max(0.0, min(1.0, (v - lo) / span))
        idx = min(len(SPARK_CHARS) - 1, int(round(norm * (len(SPARK_CHARS) - 1))))
        out.append(SPARK_CHARS[idx])
    return "".join(out)


def format_readme_block(state: dict) -> str:
    epoch = int(state["epoch"])
    loss = float(state["loss"])
    spark = render_sparkline(state["history"])
    recent = state.get("recent_trainers", [])[:5]
    trainers_str = " · ".join(f"@{item['user']}" for item in recent) if recent else "@nguyenvietnhan"
    last_date = recent[0]["date"] if recent else dt.date.today().isoformat()

    return (
        f"{START_MARKER}\n"
        "```text\n"
        f"epoch {epoch:03d}  │  loss {loss:.4f}  │  curve {spark}  │  updated {last_date}\n"
        f"recent     │  {trainers_str}\n"
        "```\n"
        f"{END_MARKER}"
    )


def main() -> int:
    raw_user = os.environ.get("TRAINER_USER") or (sys.argv[1] if len(sys.argv) > 1 else "nguyenvietnhan")
    user = sanitize_username(raw_user)
    today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")

    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    new_epoch = int(state["epoch"]) + 1
    new_loss = next_loss(new_epoch, float(state["loss"]), user)

    history = list(state.get("history", []))
    history.append(new_loss)
    history = history[-24:]

    recent = [r for r in state.get("recent_trainers", []) if r.get("user") != user]
    recent.insert(0, {"user": user, "epoch": new_epoch, "loss": new_loss, "date": today})
    recent = recent[:5]

    state["epoch"] = new_epoch
    state["loss"] = new_loss
    state["history"] = history
    state["recent_trainers"] = recent

    STATE_PATH.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8", newline="\n")

    readme = README_PATH.read_text(encoding="utf-8")
    pattern = re.compile(rf"{re.escape(START_MARKER)}[\s\S]*?{re.escape(END_MARKER)}")
    if not pattern.search(readme):
        raise RuntimeError("Missing TRAIN:START / TRAIN:END markers in README.md")

    updated_readme = pattern.sub(format_readme_block(state), readme, count=1)
    README_PATH.write_text(updated_readme, encoding="utf-8", newline="\n")

    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as fh:
            fh.write(f"epoch={new_epoch}\n")
            fh.write(f"loss={new_loss:.4f}\n")
            fh.write(f"trainer={user}\n")

    print(f"Step complete: epoch={new_epoch}, loss={new_loss:.4f}, trainer=@{user}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
