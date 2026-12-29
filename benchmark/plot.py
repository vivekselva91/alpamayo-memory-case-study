"""Draw results/memory_growth.png from the JSON files in results/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1] / "results"
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
series = [("upstream", "Current code", "#257de0", 0), ("cache_off", "Cache off", "#f47230", 9),
          ("fix", "With the fix", "#00b894", -9)]
fig, ax = plt.subplots(figsize=(8, 4.2), dpi=160, facecolor=SURFACE)
ax.set_facecolor(SURFACE)
for name, label, color, nudge in series:
    y = json.loads((root / f"{name}.json").read_text())["growth_mb"]
    x = range(1, len(y) + 1)
    ax.plot(x, y, color=color, lw=2, solid_capstyle="round")
    ax.plot(len(y), y[-1], "o", color=color, ms=8, mec=SURFACE, mew=2, clip_on=False, zorder=5)
    ax.annotate(f"{label}: {y[-1]:,.0f} MB", (len(y), y[-1]), xytext=(9, nudge),
                textcoords="offset points", va="center", color=INK, fontsize=9.5)
ax.set(xlim=(0, 80), ylim=(0, 3000), xlabel="Clips read by one worker", ylabel="Memory growth (MB)")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True)
ax.tick_params(colors=MUTED, length=0); ax.xaxis.label.set_color(MUTED); ax.yaxis.label.set_color(MUTED)
for side in ax.spines.values():
    side.set_visible(False)
fig.suptitle("Memory keeps climbing in the current code and levels off with the fix", x=.02, ha="left",
             fontsize=12, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0, 1, .98)); fig.subplots_adjust(right=.76)
fig.savefig(root / "memory_growth.png", facecolor=SURFACE)
