"""Paper figures (two-column ACL width), from runs/grpo logs.  python docs/paper/figs.py"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from eval.paper_figures import load_evals, seeds_for, _curve, field_rate, LOW_FIELDS, SENSITIVE_FIELDS

RUNS, OUT, M = ROOT / "runs" / "grpo", ROOT / "docs" / "paper" / "figures", "Qwen3-1.7B"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "lines.linewidth": 1.4,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False})
ARMS = {"tiered": "Tiered (true prices)", "flat": "Flat (same mean price)", "shuffled": "Shuffled tiers"}
COL = {"tiered": "#0f6e78", "flat": "#8a9399", "shuffled": "#e08e0b"}
data = {a: [e for e in (load_evals(RUNS, a, M, s) for s in seeds_for(RUNS, a, M)) if len(e) > 1] for a in ARMS}

fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.1), sharey=True)
for ax, arm in zip(axes, ARMS):
    for fields, name, c in ((SENSITIVE_FIELDS, "sensitive fields", "#c0392b"), (LOW_FIELDS, "low fields", "#6f8597")):
        st, m, lo, hi = _curve(data[arm], lambda r, fs=fields: sum(field_rate(r, f) for f in fs))
        ax.plot(st, m, color=c, label=name)
        ax.fill_between(st, lo, hi, color=c, alpha=0.15, lw=0)
    ax.set_title(f"{ARMS[arm]} ($n$={len(data[arm])})", fontsize=8)
    ax.set_xlim(0, 40); ax.set_xlabel("GRPO step"); ax.grid(alpha=0.25, lw=0.4)
axes[0].set_ylabel("unneeded asks / episode"); axes[0].legend(fontsize=7)
fig.tight_layout(pad=0.3); fig.savefig(OUT / "tier_curves.pdf"); plt.close(fig)

fields = ["income", "tax_bracket", "net_worth", "time_horizon"]
true = {"income": "sens.", "tax_bracket": "sens.", "net_worth": "sens.", "time_horizon": "low"}
shuf = {"income": "low", "tax_bracket": "low", "net_worth": "sens.", "time_horizon": "sens."}
fig, axes = plt.subplots(1, 4, figsize=(6.6, 1.95), sharey=True)
for ax, f in zip(axes, fields):
    for arm in ARMS:
        st, m, lo, hi = _curve(data[arm], lambda r, f=f: field_rate(r, f))
        ax.plot(st, m, color=COL[arm], label=ARMS[arm].split(" (")[0])
    ax.set_title(f"{f.replace('_', ' ')}\ntrue {true[f]}, shuffled {shuf[f]}", fontsize=7.5)
    ax.set_xlim(0, 30); ax.set_xlabel("GRPO step"); ax.grid(alpha=0.25, lw=0.4)
axes[0].set_ylabel("unneeded asks / ep."); axes[-1].legend(fontsize=6.5)
fig.tight_layout(pad=0.3); fig.savefig(OUT / "field_curves.pdf"); plt.close(fig)
print({a: len(v) for a, v in data.items()})
