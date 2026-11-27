#!/usr/bin/env python3
"""Run +1 interactive training step on the profile checkpoint and re-render unified telemetry SVGs."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
STATE_PATH = ROOT / "data" / "training_state.json"

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import render_telemetry  # noqa: E402


def sanitize_username(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9-]", "", raw.strip())
    return cleaned[:39] or "anonymous"


def next_loss(epoch: int, prev_loss: float, username: str) -> float:
    floor = 0.035
    decay = 0.915
    h = int(hashlib.sha256(f"{epoch}:{username}".encode("utf-8")).hexdigest()[:8], 16)
    unit = (h / 0xFFFFFFFF) * 2.0 - 1.0
    gap = max(0.002, prev_loss - floor)
    updated = floor + gap * decay + unit * min(0.012, gap * 0.14)
    return round(max(floor, min(0.95, updated)), 4)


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
    recent = recent[:4]

    state["epoch"] = new_epoch
    state["loss"] = new_loss
    state["history"] = history
    state["recent_trainers"] = recent

    STATE_PATH.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8", newline="\n")

    # Immediately re-render unified Dark & Light Telemetry SVGs (Braille loss curve + 3D skyline)
    render_telemetry.main()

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
