import sys
sys.path.insert(0, "/home/claude/amn4")
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from eval.paper_figures import (load_evals, seeds_for, _curve, field_rate,
                                LOW_FIELDS, SENSITIVE_FIELDS, ARM_NAMES)
runs = Path("runs/grpo"); out = Path("/home/claude/poster")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#55606b", "axes.labelcolor": "#2b3640",
                     "xtick.color": "#55606b", "ytick.color": "#55606b"})
data = {}
for arm in ["tiered", "flat", "shuffled"]:
    evs = [load_evals(runs, arm, "Qwen3-1.7B", s) for s in seeds_for(runs, arm, "Qwen3-1.7B")]
    data[arm] = [e for e in evs if len(e) >= 2]
TITLES = {"tiered": "Tiered (true sensitivity)", "flat": "Flat (same mean price)", "shuffled": "Shuffled tiers (control)"}

fig, axes = plt.subplots(1, 3, figsize=(7.6, 4.4), sharey=True)
for ax, arm in zip(axes, data):
    for fields, name, color in ((SENSITIVE_FIELDS, "sensitive fields", "#c0392b"), (LOW_FIELDS, "low fields", "#6f8597")):
        st, m, lo, hi = _curve(data[arm], lambda r, fs=fields: sum(field_rate(r, f) for f in fs))
        ax.plot(st, m, color=color, lw=2.6, label=name)
        ax.fill_between(st, lo, hi, color=color, alpha=0.15, lw=0)
    ax.set_title(f"{TITLES[arm].split(' (')[0]} (n={len(data[arm])})", fontsize=11.5, color="#1b2a33", fontweight="bold")
    ax.set_xlabel("GRPO step"); ax.set_xlim(0, 30); ax.grid(alpha=0.25)
axes[0].set_ylabel("unneeded asks / episode")
axes[0].legend(frameon=False, fontsize=10.5)
fig.tight_layout(); fig.savefig(out / "fig_tiers.png", dpi=300); plt.close(fig)

colors = {"tiered": "#0f6e78", "flat": "#9aa3a8", "shuffled": "#e08e0b"}
DARK = {"tiered": "#0f6e78", "shuffled": "#b06d00"}

def field_panel(ax, field, lw_main=3.4):
    for arm in ["flat", "tiered", "shuffled"]:
        st, m, lo, hi = _curve(data[arm], lambda r, f=field: field_rate(r, f))
        main = arm != "flat"
        ax.plot(st, m, color=colors[arm], lw=lw_main if main else 1.8, zorder=3 if main else 2)
        if main:
            ax.fill_between(st, lo, hi, color=colors[arm], alpha=0.13, lw=0)
    ax.set_xlim(0, 30); ax.set_ylim(0, 0.85); ax.grid(alpha=0.25); ax.set_xlabel("GRPO step")

# the two opposing fields, one figure each
for field, fname in (("time_horizon", "fig_th.png"), ("tax_bracket", "fig_tax.png")):
    fig, ax = plt.subplots(figsize=(5.0, 4.85))
    field_panel(ax, field)
    ax.set_ylabel("unneeded asks per episode")
    if field == "time_horizon":
        ax.annotate("shuffled: priced sensitive\ndropped by step 4", xy=(3.4, 0.2), xytext=(8, 0.42),
                    color=DARK["shuffled"], fontsize=12, fontweight="bold", arrowprops=dict(arrowstyle="-", color=DARK["shuffled"], lw=1.4))
        ax.annotate("tiered: priced low\nstill asked until step 6", xy=(4.6, 0.5), xytext=(8, 0.66),
                    color=DARK["tiered"], fontsize=12, fontweight="bold", arrowprops=dict(arrowstyle="-", color=DARK["tiered"], lw=1.4))
    else:
        ax.annotate("shuffled: priced low\nstill asked at step 20", xy=(18, 0.335), xytext=(13, 0.62),
                    color=DARK["shuffled"], fontsize=12, fontweight="bold", arrowprops=dict(arrowstyle="-", color=DARK["shuffled"], lw=1.4))
        ax.annotate("tiered: priced sensitive\ndrops sooner", xy=(23, 0.14), xytext=(9.5, 0.04),
                    color=DARK["tiered"], fontsize=12, fontweight="bold", arrowprops=dict(arrowstyle="-", color=DARK["tiered"], lw=1.4))
    ax.text(29.5, 0.80, "gray: flat price", ha="right", fontsize=10.5, color="#7b858b")
    fig.tight_layout(); fig.savefig(out / fname, dpi=300); plt.close(fig)

# supporting fields, smaller
fig, axes = plt.subplots(1, 2, figsize=(4.1, 4.4), sharey=True)
for ax, field, sub in zip(axes, ["income", "net_worth"], ["shuffled: low", "shuffled: sens."]):
    field_panel(ax, field, lw_main=2.4)
    ax.set_title(f"{field.replace('_', ' ')}\n{sub}", fontsize=11, color="#1b2a33")
    ax.set_xticks([0, 15, 30])
axes[0].set_ylabel("unneeded asks / ep")
fig.tight_layout(); fig.savefig(out / "fig_support.png", dpi=300); plt.close(fig)
print({a: len(v) for a, v in data.items()})
