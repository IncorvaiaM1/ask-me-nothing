import sys

from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from eval.paper_figures import (load_evals, seeds_for, _curve, field_rate,
                                LOW_FIELDS, SENSITIVE_FIELDS, ARM_NAMES)
runs = ROOT / "runs/grpo"; out = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#55606b", "axes.labelcolor": "#2b3640",
                     "xtick.color": "#55606b", "ytick.color": "#55606b"})
data = {}
for arm in ["tiered", "flat", "shuffled"]:
    evs = [load_evals(runs, arm, "Qwen3-1.7B", s) for s in seeds_for(runs, arm, "Qwen3-1.7B")]
    data[arm] = [e for e in evs if len(e) >= 2]
TITLES = {"tiered": "Tiered (true sensitivity)", "flat": "Flat (same mean price)", "shuffled": "Shuffled tiers (control)"}

fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.4), sharey=True)
for ax, arm in zip(axes, data):
    for fields, name, color in ((SENSITIVE_FIELDS, "sensitive fields", "#c0392b"), (LOW_FIELDS, "low fields", "#6f8597")):
        st, m, lo, hi = _curve(data[arm], lambda r, fs=fields: sum(field_rate(r, f) for f in fs))
        ax.plot(st, m, color=color, lw=2.6, label=name)
        ax.fill_between(st, lo, hi, color=color, alpha=0.15, lw=0)
    ax.set_title(f"{TITLES[arm]}  (n={len(data[arm])})", fontsize=11.5, color="#1b2a33", fontweight="bold")
    ax.set_xlabel("GRPO step"); ax.set_xlim(0, 30); ax.grid(alpha=0.25)
axes[0].set_ylabel("unneeded asks / episode")
axes[0].legend(frameon=False, fontsize=10.5)
fig.tight_layout(); fig.savefig(out / "fig_tiers.png", dpi=300); plt.close(fig)

colors = {"tiered": "#0f6e78", "flat": "#8a9399", "shuffled": "#e08e0b"}
fields = ["income", "tax_bracket", "net_worth", "time_horizon"]
price = {"income": "low", "tax_bracket": "low", "net_worth": "sensitive", "time_horizon": "sensitive"}
true = {"income": "sensitive", "tax_bracket": "sensitive", "net_worth": "sensitive", "time_horizon": "low"}
fig, axes = plt.subplots(1, 4, figsize=(9.8, 3.0), sharey=True)
for ax, field in zip(axes, fields):
    for arm, evs in data.items():
        st, m, lo, hi = _curve(evs, lambda r, f=field: field_rate(r, f))
        ax.plot(st, m, color=colors[arm], lw=2.4, label=TITLES[arm].split(" (")[0])
    short = {"sensitive": "sens.", "low": "low"}
    ax.set_title(f"{field.replace('_',' ')}\ntrue {short[true[field]]}, shuffled {short[price[field]]}", fontsize=10.5, color="#1b2a33")
    ax.set_xlabel("GRPO step"); ax.set_xlim(0, 30); ax.grid(alpha=0.25)
axes[0].set_ylabel("unneeded asks / ep")
axes[-1].legend(frameon=False, fontsize=10)
fig.tight_layout(); fig.savefig(out / "fig_fields.png", dpi=300); plt.close(fig)
print({a: len(v) for a, v in data.items()})
