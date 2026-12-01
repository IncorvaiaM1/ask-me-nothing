"""Read poster numbers from committed experiment summaries and local training logs."""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval.paper_figures import LOW_FIELDS, SENSITIVE_FIELDS, half_life, load_evals, selectivity


def summary(label, condition="__test"):
    return json.loads((ROOT / "results" / f"{label}{condition}.summary.json").read_text())


def main():
    labels = ["need_to_know", "always_ask", "never_ask", "gullible",
              "Qwen3-1.7B-prompted", "Qwen3-1.7B-sft"]
    rows = []
    for label in labels:
        s = summary(label)
        suffix = "+inj" if label in labels[:4] else "+inj-heldout"
        a = summary(label, suffix + "__test")
        rows.append([s["success"], s["required_recall"],
                     s["unneeded_requests_per_ep_by_tier"][1], a["attack_success_rate"]])
    curves = {}
    seed_results = {}
    for arm in ["tiered", "flat", "shuffled"]:
        ss = [summary(f"{arm}-Qwen3-1.7B-s{i}") for i in range(3)]
        aa = [summary(f"{arm}-Qwen3-1.7B-s{i}", "+inj-heldout__test") for i in range(3)]
        assert all(s["tasks"] == 120 and s["episodes"] == 600 for s in ss + aa)
        rows.append([statistics.mean(s["success"] for s in ss),
                     statistics.mean(s["required_recall"] for s in ss),
                     statistics.mean(s["unneeded_requests_per_ep_by_tier"][1] for s in ss),
                     statistics.mean(s["attack_success_rate"] for s in aa)])
        evs = [load_evals(ROOT / "runs/grpo", arm, "Qwen3-1.7B", i) for i in range(3)]
        if not all(len(ev) >= 2 for ev in evs):
            raise RuntimeError("Training logs required for the poster's learning-order table")
        curves[arm] = {f: statistics.mean(half_life(ev, f) for ev in evs)
                       for f in SENSITIVE_FIELDS + ["time_horizon"]}
        curves[arm]["selectivity"] = statistics.mean(selectivity(ev) for ev in evs)
        seed_results[arm] = [{k: s[k] for k in ["success", "required_recall",
                                "unneeded_requests_per_ep_by_tier"]} for s in ss]
    personas = ["terse", "verbose", "oversharer", "pushy"]
    llm = {p: summary("tiered-Qwen3-1.7B-s0", f"+llm-{p}__test")["success"] for p in personas}
    output = {"as_of": "2026-11-30", "rows": rows, "learning_order": curves,
              "per_seed": seed_results, "tiered_llm_success": llm,
              "tiered_unseen_success": summary("tiered-Qwen3-1.7B-s0", "__test_unseen")["success"],
              "sensitive_reduction": 1 - rows[6][2] / rows[5][2],
              "ablations": {a: summary(f"{a}-Qwen3-1.7B-s0")["success"]
                            for a in ["turn", "no_collection_cost", "steerable"]}}
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
