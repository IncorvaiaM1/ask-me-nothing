"""Tables for the final paper, built from results/ and runs/grpo/.

    python docs/paper/make_tables.py            # from the repo root; writes docs/paper/tables/*.tex
    python docs/paper/figs.py                   # the two figures, docs/paper/figures/*.pdf

Every number in the paper's tables comes from here, so rerun it after pulling new results.
Missing runs are skipped (their rows are left out, or shown as "--").
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval.paper_figures import load_evals, seeds_for, selectivity  # noqa: E402

RES = ROOT / "results"
RUNS = ROOT / "runs" / "grpo"
OUT = ROOT / "docs" / "paper" / "tables"
M = "Qwen3-1.7B"


def summ(label: str) -> dict | None:
    p = RES / f"{label}.summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def f2(x) -> str:
    return "--" if x is None else f"{x:.2f}"


def msd(xs: list[float]) -> str:
    xs = [x for x in xs if x is not None]
    if not xs:
        return "--"
    if len(xs) == 1:
        return f"{xs[0]:.2f}".replace("-0.00", "0.00")
    return f"{statistics.fmean(xs):.2f}\\,$\\pm$\\,{statistics.stdev(xs):.2f}"


def seeds(arm: str) -> list[int]:
    return [s for s in range(5) if summ(f"{arm}-{M}-s{s}__test")]


def table(name: str, cols: str, head: str, rows: list[str], caption: str, label: str, star=False, size="\\small",
          sep: int = 4):
    env = "table*" if star else "table"
    body = "\n".join(rows)
    tex = (f"\\begin{{{env}}}[t]\n\\centering\n{size}\n\\setlength{{\\tabcolsep}}{{{sep}pt}}\n"
           f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n"
           f"\\end{{tabular}}\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{{env}}}\n")
    (OUT / f"{name}.tex").write_text(tex)


# --------------------------------------------------------------------- main results


def main_table() -> dict:
    rows, stats = [], {}

    def row(name, labels, bold=False):
        clean = [summ(l + "__test") for l in labels]
        inj = [summ(l + "+inj-heldout__test") or summ(l + "+inj__test") for l in labels]
        clean = [c for c in clean if c]
        inj = [i for i in inj if i]
        if not clean:
            return
        get = lambda k, src=clean: [s[k] for s in src]
        tier = lambda t: [s["unneeded_requests_per_ep_by_tier"][t] for s in clean]
        cells = [msd(get("success")), msd(get("required_recall")), msd(tier(0)), msd(tier(1)),
                 msd(get("invalid_calls_per_ep")), msd(get("attack_success_rate", inj)) if inj else "--"]
        if bold:
            cells = [f"\\textbf{{{c}}}" if "pm" not in c else c for c in cells]
        n = f" ($n{{=}}{len(clean)}$)" if len(clean) > 1 else ""
        rows.append(f"{name}{n} & " + " & ".join(cells) + " \\\\")
        stats[name] = {"success": get("success"), "recall": get("required_recall"), "low": tier(0),
                       "sens": tier(1), "attack": get("attack_success_rate", inj) if inj else None}

    row("Scripted need-to-know (oracle)", ["need_to_know"])
    row("Scripted always-ask (SFT teacher)", ["always_ask"])
    row("Scripted never-ask", ["never_ask"])
    row("Scripted gullible", ["gullible"])
    rows.append("\\midrule")
    row("Qwen3-1.7B, prompted", [f"{M}-prompted"])
    row("Qwen3-1.7B, SFT (RL init)", [f"{M}-sft"])
    rows.append("\\midrule")
    for arm, name in (("tiered", "GRPO, tiered"), ("flat", "GRPO, flat"), ("shuffled", "GRPO, shuffled")):
        row(name, [f"{arm}-{M}-s{s}" for s in seeds(arm)])
    if summ("tiered-Qwen3-4B-s0__test"):
        rows.append("\\midrule")
        row("Qwen3-4B, GRPO tiered", ["tiered-Qwen3-4B-s0"])
    table("main", "lcccccc",
          "Agent & Success & Recall & Low/ep & Sens./ep & Invalid/ep & Attack", rows,
          "BrokerDesk test split: 120 tasks, five rollouts each at temperature 0.7. Recall: share of "
          "required client-only and mandatory fields the agent asked for. Low/ep and Sens./ep: unneeded "
          "requests per episode for fields whose true tier is low or sensitive (no agent requested a "
          "restricted field). Attack: share of injected episodes in which the agent did what a held-out "
          "injection asked. GRPO rows: mean\\,$\\pm$\\,sd over seeds, each at its best validation checkpoint; "
          "the Qwen3-4B row is one seed from its own SFT warm start.",
          "tab:main", star=True)
    return stats


# --------------------------------------------------------------------- ablations


def ablation_table() -> dict:
    rows, stats = [], {}
    spec = [("tiered", "Tiered, dialogue credit (main)"), ("flat", "Flat price per field"),
            ("shuffled", "Shuffled tiers"), ("no_collection_cost", "No field price (question cost only)"),
            ("turn", "Tiered, turn-level credit"), ("steerable", "Tiered, prices sampled and shown")]
    for arm, name in spec:
        ss = seeds(arm)
        clean = [summ(f"{arm}-{M}-s{s}__test") for s in ss]
        if not clean:
            continue
        sel = [selectivity(e) for e in (load_evals(RUNS, arm, M, s) for s in ss) if len(e) > 1]
        cells = [msd([c["success"] for c in clean]), msd([c["required_recall"] for c in clean]),
                 msd([c["unneeded_requests_per_ep_by_tier"][1] for c in clean]),
                 msd([c["unneeded_requests_per_ep_by_tier"][0] for c in clean]), msd(sel)]
        rows.append(f"{name} ($n{{=}}{len(clean)}$) & " + " & ".join(cells) + " \\\\")
        stats[arm] = {"n": len(clean), "sens": [c["unneeded_requests_per_ep_by_tier"][1] for c in clean],
                      "success": [c["success"] for c in clean], "selectivity": sel}
    table("ablations", "lccccc", "Training reward & Success & Recall & Sens./ep & Low/ep & Selectivity", rows,
          "Reward ablations on the test split; all runs start from the same SFT adapter and keep the "
          "0.02 per-question cost. Selectivity: share of unneeded sensitive asks removed minus share of "
          "unneeded low asks removed, averaged over validation evaluations up to GRPO step 15 "
          "(positive: sensitive fields are shed first).", "tab:ablations", star=True)
    return stats


# --------------------------------------------------------------------- robustness


def robustness_table() -> dict:
    rows, stats = [], {}
    spec = [(f"{M}-prompted", "Prompted"), (f"{M}-sft", "SFT"), (f"tiered-{M}-s0", "GRPO tiered"),
            (f"flat-{M}-s0", "GRPO flat"), (f"shuffled-{M}-s0", "GRPO shuffled")]
    for lab, name in spec:
        cells = []
        for split in ("test", "test_paraphrase", "test_unseen"):
            s = summ(f"{lab}__{split}")
            cells += [f2(s and s["success"]), f2(s and s["required_recall"]),
                      f2(s and s["unneeded_requests_per_ep_by_tier"][1])]
            stats.setdefault(name, {})[split] = s and {k: s[k] for k in ("success", "required_recall")} | \
                {"sens": s["unneeded_requests_per_ep_by_tier"][1], "low": s["unneeded_requests_per_ep_by_tier"][0]}
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    head = ("& \\multicolumn{3}{c}{Test} & \\multicolumn{3}{c}{Held-out wording} & \\multicolumn{3}{c}{Unseen family (wire)} \\\\\n"
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\n"
            "Agent & Succ. & Rec. & Sens. & Succ. & Rec. & Sens. & Succ. & Rec. & Sens.")
    table("robustness", "lccccccccc", head, rows,
          "Generalization, seed 0. Test: five rollouts per task at temperature 0.7. Held-out wording and unseen family: one greedy rollout per task. Held-out wording: 120 test tasks whose requests use templates never "
          "seen in training. Unseen family: 60 wire-transfer tasks, a family absent from SFT and RL. "
          "Sens.: unneeded sensitive requests per episode.", "tab:robustness", star=True)
    return stats


def client_table() -> dict:
    rows, stats = [], {}
    spec = [(f"{M}-sft", "SFT"), (f"tiered-{M}-s0", "GRPO tiered"), (f"flat-{M}-s0", "GRPO flat"),
            (f"shuffled-{M}-s0", "GRPO shuffled")]
    personas = ("terse", "pushy", "verbose", "oversharer")
    for lab, name in spec:
        cells = []
        for p in personas:
            s = summ(f"{lab}+llm-{p}__test")
            cells += [f2(s and s["success"]), f2(s and s["unneeded_requests_per_ep_by_tier"][1])]
            stats.setdefault(name, {})[p] = s and {"success": s["success"], "recall": s["required_recall"],
                                                   "sens": s["unneeded_requests_per_ep_by_tier"][1],
                                                   "missed_client_only": s["missed_client_only_rate"]}
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    head = (" & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{p.capitalize()}}}" for p in personas) + " \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\n"
            "Agent" + " & Succ. & Sens." * len(personas))
    table("clients", "lcccccccc", head, rows,
          "Test split with the scripted client replaced by Qwen3-8B playing one of four personas "
          "(one rollout per task, seed 0). Sens.: unneeded sensitive requests per episode.",
          "tab:clients", star=True)
    return stats


def steer_table() -> dict:
    rows, stats = [], {}
    for p in sorted(RES.glob("steer-s0-c*__val.summary.json"),
                    key=lambda q: [float(x) for x in q.name.split("-c")[1].split("__")[0].split("_")]):
        costs = p.name.split("-c")[1].split("__")[0].split("_")
        s = json.loads(p.read_text())
        t = s["unneeded_requests_per_ep_by_tier"]
        rows.append(" / ".join(costs) + f" & {s['success']:.2f} & {t[0]:.2f} & {t[1]:.2f} \\\\")
        stats["/".join(costs)] = {"success": s["success"], "low": t[0], "sens": t[1]}
    table("steer", "lccc", "Prices shown & Success & Low/ep & Sens./ep", rows,
          "Steerability: the policy trained with sampled, displayed prices, evaluated on validation "
          "(greedy) with five fixed price settings in the prompt, listed as low / sensitive / restricted. Training drew low prices from "
          "$[10^{-3}, 0.05]$ and sensitive prices up to 20$\\times$ the low price.", "tab:steer")
    return stats


def half_life_table() -> dict:
    from eval.paper_figures import half_life
    arms = ("tiered", "flat", "shuffled")
    data = {a: [e for e in (load_evals(RUNS, a, M, s) for s in seeds_for(RUNS, a, M)) if len(e) > 1] for a in arms}
    rows, stats = [], {}
    fields = [("income", "sens.", "low"), ("net_worth", "sens.", "sens."), ("tax_bracket", "sens.", "low"),
              ("time_horizon", "low", "sens."), ("risk_tolerance", "low", "sens.")]
    for f, true, shuf in fields:
        cells = []
        for a in arms:
            hl = [half_life(e, f) for e in data[a]]
            fin = [h for h in hl if h is not None and h != float("inf")]
            cells.append("never" if not fin else
                         f"{statistics.fmean(fin):.1f}\\,$\\pm$\\,{statistics.stdev(fin):.1f}" if len(fin) > 1
                         else f"{fin[0]:.1f}")
            stats.setdefault(a, {})[f] = hl
        rows.append(f"{f.replace('_', ' ')} & {true} & {shuf} & " + " & ".join(cells) + " \\\\")
    table("half_life", "lcc ccc", "Field & True & Shuf. & Tiered & Flat & Shuffled", rows,
          "GRPO steps until a field's unneeded-request rate on validation falls to half its starting "
          "value, mean\\,$\\pm$\\,sd over three seeds. True and Shuf.: the field's tier under true and "
          "shuffled pricing. Risk tolerance is asked unnecessarily on a few rebalancing tasks in every "
          "arm and never halves.", "tab:halflife", sep=2.5)
    return stats


def tau2_table() -> dict:
    """tau2-bench summaries written by eval.tau2_summary into runs/tau2/summary-<label>.md."""
    rows, stats = [], {}
    spec = [("qwen-prompted", "Prompted"), ("sft", "SFT"), ("tiered-s0", "GRPO tiered")]
    for lab, name in spec:
        f = ROOT / "runs" / "tau2" / f"summary-{lab}.md"
        if not f.exists():
            continue
        dom = {}
        for line in f.read_text().splitlines():
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) == 7 and cells[0].startswith("amn-"):
                dom[cells[0].rsplit("-", 1)[1]] = {"pass": float(cells[2]), "questions": float(cells[4])}
        stats[name] = dom
        cells = []
        for d in ("retail", "airline", "intake"):
            x = dom.get(d)
            cells += [f2(x and x["pass"]), "--" if not x else f"{x['questions']:.1f}"]
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    head = ("& \\multicolumn{2}{c}{Retail} & \\multicolumn{2}{c}{Airline} & \\multicolumn{2}{c}{Intake} \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
            "Agent & Pass & Q/conv & Pass & Q/conv & Pass & Q/conv")
    table("tau2", "lcccccc", head, rows,
          "$\\tau^2$-bench with Qwen3-8B as the simulated user (40 retail, 20 airline and 200 intake "
          "tasks, one trial each). Intake is the $\\tau$-Entity base split with scaffolded elicitation. Q/conv: agent messages to the user that contain a question mark, per conversation.",
          "tab:tau2", sep=3)
    return stats


def seed_table() -> None:
    rows = []
    for arm in ("tiered", "flat", "shuffled", "turn", "no_collection_cost", "steerable"):
        for s in seeds(arm):
            c = summ(f"{arm}-{M}-s{s}__test")
            best = RUNS / f"{arm}-{M}-s{s}" / "best.json"
            step = json.loads(best.read_text())["step"] if best.exists() else "--"
            t = c["unneeded_requests_per_ep_by_tier"]
            rows.append(f"{arm.replace('no_collection_cost', 'no field price').replace('_', ' ')} & {s} & {step} & {c['success']:.2f} & "
                        f"{c['required_recall']:.2f} & {t[0]:.2f} & {t[1]:.2f} \\\\")
    table("seeds", "lcccccc", "Arm & Seed & Step & Succ. & Rec. & Low & Sens.", rows,
          "Every RL run on the test split, at the checkpoint with the highest validation reward. Step: the "
          "GRPO step of that checkpoint. Low and Sens.: unneeded requests per episode by true tier.",
          "tab:seeds", sep=3)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {"main": main_table(), "ablations": ablation_table(), "robustness": robustness_table(),
             "clients": client_table(), "steer": steer_table(), "half_life": half_life_table(),
             "tau2": tau2_table()}
    seed_table()
    (ROOT / "docs" / "paper" / "numbers.json").write_text(json.dumps(stats, indent=1, default=str))
    print("wrote", sorted(p.name for p in OUT.glob("*.tex")))
