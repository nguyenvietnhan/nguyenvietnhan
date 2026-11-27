#!/usr/bin/env python3
"""Render unified Dark & Light Telemetry SVGs:
- Left pane: Live Interactive Checkpoint (Braille Loss Curve from data/training_state.json)
- Right pane: Custom 28-Week 3D Isometric Contribution Skyline (matching Zinc monochrome system)
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import subprocess
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
STATE_PATH = ROOT / "data" / "training_state.json"
CONTRIB_CACHE_PATH = ROOT / "data" / "contributions_cache.json"
ASSETS_DIR = ROOT / "assets"

DOT_BITS = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)

GRAPHQL_QUERY = """
query($login: String!) {
  user(login: $login) {
    contributionsCollection {
      contributionCalendar {
        totalContributions
        weeks {
          contributionDays {
            date
            contributionCount
            contributionLevel
          }
        }
      }
    }
  }
}
"""


def fetch_contributions(username: str) -> dict:
    """Fetch GitHub contribution calendar via GITHUB_TOKEN (Actions) or gh CLI (local), with JSON cache fallback."""
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    data = None

    if token:
        payload = json.dumps({"query": GRAPHQL_QUERY, "variables": {"login": username}}).encode("utf-8")
        req = urllib.request.Request(
            "https://api.github.com/graphql",
            data=payload,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "User-Agent": "nguyenvietnhan-profile-renderer",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                parsed = json.loads(resp.read().decode("utf-8"))
                data = parsed["data"]["user"]["contributionsCollection"]["contributionCalendar"]
        except Exception as exc:
            print(f"GraphQL API fetch warning: {exc}")

    if data is None:
        try:
            out = subprocess.check_output(
                [
                    "gh", "api", "graphql",
                    "-f", f"query={GRAPHQL_QUERY}",
                    "-F", f"login={username}",
                    "--jq", ".data.user.contributionsCollection.contributionCalendar",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
            data = json.loads(out)
        except Exception as exc:
            print(f"gh CLI fetch warning: {exc}")

    if data is not None:
        CONTRIB_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CONTRIB_CACHE_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
        return data

    if CONTRIB_CACHE_PATH.exists():
        return json.loads(CONTRIB_CACHE_PATH.read_text(encoding="utf-8"))

    # Minimal fallback if offline and no cache yet
    return {"totalContributions": 0, "weeks": []}


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_braille_loss_history(history: list[float], cols: int = 44, rows: int = 5) -> list[list[tuple[str, int]]]:
    """Plot real checkpoint loss history cleanly onto an 88x20 sub-pixel Braille canvas."""
    pw = cols * 2
    ph = rows * 4
    masks = [[0] * cols for _ in range(rows)]
    tiers = [[0] * cols for _ in range(rows)]

    def plot(ix: int, iy: int, t: int) -> None:
        if 0 <= ix < pw and 0 <= iy < ph:
            c, r = ix // 2, iy // 4
            masks[r][c] |= DOT_BITS[iy % 4][ix % 2]
            if t > tiers[r][c]:
                tiers[r][c] = t

    # Clean dotted x-axis baseline
    for ix in range(0, pw, 2):
        plot(ix, ph - 1, 0)

    vals = history[-24:] if history else [0.5]
    lo = 0.0
    hi = max(0.95, max(vals))

    # Interpolate real history points smoothly across canvas width so even 6 points look sleek and sharp
    if len(vals) == 1:
        pts_x = [0, pw - 1]
        pts_y = [vals[0], vals[0]]
    else:
        # Leave small right breathing space for future steps (fill up to 85% width when < 16 steps)
        fill_ratio = min(0.96, 0.45 + 0.51 * min(1.0, (len(vals) - 1) / 14.0))
        max_x = int(round((pw - 2) * fill_ratio))
        pts_x = [int(round(i * max_x / (len(vals) - 1))) for i in range(len(vals))]
        pts_y = vals

    def val_to_y(v: float) -> int:
        norm = max(0.02, min(0.96, (v - lo) / max(1e-6, hi - lo)))
        return int(round((1.0 - norm) * (ph - 3))) + 1

    # Draw crisp piecewise segments between real checkpoint points
    for i in range(len(pts_x) - 1):
        x0, y0 = pts_x[i], val_to_y(pts_y[i])
        x1, y1 = pts_x[i + 1], val_to_y(pts_y[i + 1])
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        is_last_seg = (i == len(pts_x) - 2)
        for s in range(steps + 1):
            u = s / steps
            ix = int(round(x0 + (x1 - x0) * u))
            iy = int(round(y0 + (y1 - y0) * u))
            plot(ix, iy, 3 if (is_last_seg and u > 0.72) else 2)

    # Mark each recorded step subtly + highlight latest checkpoint point brightly
    for i, (px, pv) in enumerate(zip(pts_x, pts_y)):
        py = val_to_y(pv)
        if i == len(pts_x) - 1:
            for ox, oy in ((0, 0), (-1, 0), (0, -1), (-1, -1)):
                plot(px + ox, py + oy, 3)
        else:
            plot(px, py, 2)

    # Subtle dotted horizontal guide from latest loss to right edge showing remaining room to converge
    last_x = pts_x[-1]
    last_y = val_to_y(pts_y[-1])
    for ix in range(last_x + 3, pw, 3):
        plot(ix, last_y, 0)

    return [[(chr(0x2800 | masks[r][c]), tiers[r][c]) for c in range(cols)] for r in range(rows)]


def row_to_tspans(row: list[tuple[str, int]]) -> str:
    parts = []
    cur_t = None
    buf = []
    for ch, t in row:
        if cur_t is not None and t != cur_t:
            txt = esc("".join(buf))
            parts.append(txt if cur_t == 0 else f'<tspan class="c{cur_t}">{txt}</tspan>')
            buf = []
        cur_t = t
        buf.append(ch)
    if buf and cur_t is not None:
        txt = esc("".join(buf))
        parts.append(txt if cur_t == 0 else f'<tspan class="c{cur_t}">{txt}</tspan>')
    return "".join(parts)


def render_iso_skyline(calendar: dict, mode: str) -> tuple[str, int, int, int]:
    """Render a compact, ultra-crisp 28-week 3D isometric monochrome Zinc skyline SVG group."""
    weeks = calendar.get("weeks", [])
    # Keep the most recent 28 weeks (fits May -> Nov 2026 cleanly with zero empty dead half!)
    recent_weeks = weeks[-28:] if len(weeks) > 28 else weeks
    total_contribs = int(calendar.get("totalContributions", 0))

    max_day = 1
    peak_week = 0
    for w in recent_weeks:
        wsum = 0
        for d in w.get("contributionDays", []):
            cnt = int(d.get("contributionCount", 0))
            wsum += cnt
            if cnt > max_day:
                max_day = cnt
        if wsum > peak_week:
            peak_week = wsum

    if mode == "dark":
        # (top, left, right) faces for 5 contribution levels (0..4) in crisp Zinc monochrome
        palette = [
            ("#1b2129", "#151a21", "#10141a"),
            ("#3f3f46", "#333339", "#27272c"),
            ("#71717a", "#5c5c64", "#48484f"),
            ("#a1a1aa", "#878790", "#6e6e76"),
            ("#f4f4f5", "#d4d4d8", "#a1a1aa"),
        ]
    else:
        palette = [
            ("#edf0f3", "#dfe3e8", "#cfd5dc"),
            ("#d4d4d8", "#bcbcc2", "#a5a5ac"),
            ("#a1a1aa", "#888892", "#71717a"),
            ("#52525b", "#404048", "#303036"),
            ("#18181b", "#0f0f12", "#09090b"),
        ]

    level_map = {
        "NONE": 0,
        "FIRST_QUARTILE": 1,
        "SECOND_QUARTILE": 2,
        "THIRD_QUARTILE": 3,
        "FOURTH_QUARTILE": 4,
    }

    # Isometric tile dimensions calibrated to sit dead-center inside right pane x=[462..868], y=[36..166]
    dx_u, dy_u = 10.6, 3.6
    dx_v, dy_v = -9.4, 4.9
    ox = 542.0
    oy = 42.0

    # Tile half-vectors (slightly inset for clean 1px architectural gaps between 3D blocks)
    gap = 0.86
    ux, uy = dx_u * gap, dy_u * gap
    vx, vy = dx_v * gap, dy_v * gap

    blocks = []
    # Draw strictly back-to-front (increasing w_idx, increasing d_idx) for exact painter's occlusion!
    for w_idx, week in enumerate(recent_weeks):
        days = week.get("contributionDays", [])
        for d_idx, day in enumerate(days):
            cnt = int(day.get("contributionCount", 0))
            lvl = level_map.get(day.get("contributionLevel", "NONE"), 0)
            if cnt > 0 and lvl == 0:
                lvl = 1

            # Logarithmic pillar height so small active days & high-commit bursts both look sculptural
            if cnt == 0:
                h = 2.4
            else:
                h = 5.5 + 36.0 * (math.log1p(cnt) / math.log1p(max_day))

            bx = ox + w_idx * dx_u + d_idx * dx_v
            by = oy + w_idx * dy_u + d_idx * dy_v

            # 4 corners of base diamond: N (top), E (right), S (bottom), W (left)
            nx, ny = bx, by
            ex, ey = bx + ux, by + uy
            sx, sy = bx + ux + vx, by + uy + vy
            wx, wy = bx + vx, by + vy

            top_c, left_c, right_c = palette[lvl]

            # Top face (lifted upward by -h)
            top_pts = f"{nx:.1f},{ny - h:.1f} {ex:.1f},{ey - h:.1f} {sx:.1f},{sy - h:.1f} {wx:.1f},{wy - h:.1f}"
            # Left-front face (W -> S)
            left_pts = f"{wx:.1f},{wy - h:.1f} {sx:.1f},{sy - h:.1f} {sx:.1f},{sy:.1f} {wx:.1f},{wy:.1f}"
            # Right-front face (S -> E)
            right_pts = f"{sx:.1f},{sy - h:.1f} {ex:.1f},{ey - h:.1f} {ex:.1f},{ey:.1f} {sx:.1f},{sy:.1f}"

            blocks.append(
                f'    <polygon points="{left_pts}" fill="{left_c}"/>'
                f'<polygon points="{right_pts}" fill="{right_c}"/>'
                f'<polygon points="{top_pts}" fill="{top_c}"/>'
            )

    return "\n".join(blocks), len(recent_weeks), total_contribs, peak_week


def build_telemetry_svg(state: dict, calendar: dict, mode: str) -> str:
    if mode == "dark":
        tiers = ["#30363d", "#6e7681", "#a1a1aa", "#ffffff"]
        fg_primary = "#e6edf3"
        fg_muted = "#8b949e"
        fg_subtle = "#6e7681"
        rule = "#282e36"
    else:
        tiers = ["#d0d7de", "#8c959f", "#52525b", "#09090b"]
        fg_primary = "#1f2328"
        fg_muted = "#656d76"
        fg_subtle = "#8c959f"
        rule = "#d8dee4"

    epoch = int(state.get("epoch", 1))
    loss = float(state.get("loss", 0.428))
    history = [float(v) for v in state.get("history", [loss])]
    recent = state.get("recent_trainers", [])[:4]
    trainers_str = " · ".join(f"@{r['user']}" for r in recent) if recent else "@nguyenvietnhan"
    last_date = recent[0]["date"] if recent else ""

    curve_rows = render_braille_loss_history(history, cols=45, rows=5)
    curve_xml = "\n".join(
        f'    <text x="12" y="{54.0 + r * 12.0:.1f}" class="braille" xml:space="preserve">{row_to_tspans(row)}</text>'
        for r, row in enumerate(curve_rows)
    )

    skyline_xml, n_weeks, total_contribs, peak_week = render_iso_skyline(calendar, mode=mode)

    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="880" height="196" viewBox="0 0 880 196" fill="none" role="img" aria-label="Interactive Training Checkpoint and 3D Contribution Skyline">
  <style>
    .braille {{
      font-family: "Segoe UI Symbol", "DejaVu Sans Mono", "Apple Symbols", ui-monospace, monospace;
      font-size: 12px;
      fill: {tiers[0]};
    }}
    .mono {{
      font-family: ui-monospace, "SFMono-Regular", "JetBrains Mono", "Cascadia Mono", Menlo, Consolas, monospace;
    }}
    .c1 {{ fill: {tiers[1]}; }}
    .c2 {{ fill: {tiers[2]}; }}
    .c3 {{ fill: {tiers[3]}; }}
  </style>

  <!-- Unified Top Structural Hairline -->
  <line x1="12" y1="8" x2="868" y2="8" stroke="{rule}" stroke-width="1" />

  <!-- Pane Headers -->
  <text x="12" y="28" class="mono" font-size="10.5" fill="{fg_subtle}">01 // interactive checkpoint</text>
  <text x="414" y="28" text-anchor="end" class="mono" font-size="10.5" fill="{fg_muted}">epoch {epoch:03d} · loss {loss:.4f}</text>

  <text x="462" y="28" class="mono" font-size="10.5" fill="{fg_subtle}">02 // 3d contribution skyline</text>
  <text x="868" y="28" text-anchor="end" class="mono" font-size="10.5" fill="{fg_muted}">{total_contribs} contribs · {n_weeks}w</text>

  <!-- Center Dashed Spine Divider -->
  <line x1="438" y1="20" x2="438" y2="184" stroke="{rule}" stroke-width="1" stroke-dasharray="2 4" />

  <!-- Left Pane: Live Braille Loss Curve (real data from training_state.json) -->
  <g>
{curve_xml}
  </g>

  <line x1="12" y1="128" x2="414" y2="128" stroke="{rule}" stroke-width="1" />
  <text x="12" y="150" class="mono" font-size="11" fill="{fg_muted}">recent</text>
  <text x="74" y="150" class="mono" font-size="11" fill="{fg_primary}">{esc(trainers_str)}</text>
  <text x="12" y="174" class="mono" font-size="10" fill="{fg_subtle}">steps logged: {len(history)} · last update {esc(last_date)}</text>

  <!-- Right Pane: Custom 28-Week 3D Isometric Contribution Skyline -->
  <g>
{skyline_xml}
  </g>

  <text x="462" y="182" class="mono" font-size="10" fill="{fg_subtle}">peak {peak_week}/wk · synced daily via github actions</text>
</svg>
'''


def main() -> int:
    username = os.environ.get("GITHUB_REPOSITORY_OWNER") or "nguyenvietnhan"
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    calendar = fetch_contributions(username)

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for mode in ("dark", "light"):
        out = ASSETS_DIR / f"telemetry-{mode}.svg"
        svg = build_telemetry_svg(state, calendar, mode=mode)
        out.write_text(svg, encoding="utf-8", newline="\n")
        print(f"Wrote {out} ({len(svg.encode('utf-8'))} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
