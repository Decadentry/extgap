"""Figure of E1-E2 (results/review_sim.json) -> docs/figures/review_sim.png."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
r = json.loads((ROOT / "results" / "review_sim.json").read_text())


def pick(k, rho, pub):
    for g in r["no_shift_grid"]:
        if g["k"] == k and g["rho"] == rho and g["pub_threshold"] == pub:
            return g
    raise KeyError((k, rho, pub))


rows = [
    ("no shift, k=1", pick(1, 0.8, None)),
    ("no shift, k=1, pub>=0.85", pick(1, 0.8, 0.85)),
    ("no shift, k=5, pub>=0.85", pick(5, 0.8, 0.85)),
    ("no shift, k=20, pub>=0.85", pick(20, 0.8, 0.85)),
    ("shift 0.04 only", r["shift_contrast"][0]),
    ("shift 0.6/sqrt(N) only", r["shift_contrast"][1]),
    ("shift 0.04 + k=20 + pub>=0.85", r["shift_contrast"][2]),
]
labels = [a for a, _ in rows] + ["Zhu et al. 2026 (reported)"]
small = [g["small"]["median_rel_drop_pct"] for _, g in rows] + [r["review_reported"]["median_drop_small_pct"]]
large = [g["large"]["median_rel_drop_pct"] for _, g in rows] + [r["review_reported"]["median_drop_large_pct"]]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
y = range(len(labels))
ax.barh([i + 0.2 for i in y], small, height=0.4, label="small datasets (<200)", color="#c0504d")
ax.barh([i - 0.2 for i in y], large, height=0.4, label="large datasets (>1000)", color="#4f81bd")
ax.set_yticks(list(y))
ax.set_yticklabels(labels, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("median relative drop, internal to external (%)")
ax.legend(frameon=False, fontsize=8, loc="upper right")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(ROOT / "docs" / "figures" / "review_sim.png", dpi=200)
print("ok")
