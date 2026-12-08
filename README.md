# ask-me-nothing

**Learning need-to-know clarification: multi-turn RL in a simulated brokerage desk.**

Final project for ECE 6256 / CS 6604 Conversational AI (Georgia Tech, Fall 2026, Prof. Larry Heck).
Team: Greyson McReynolds, Michael Incorvaia, Heeba Merchant, Canting Zhu.

## The idea

In financial dialogue every clarifying question can request client data. We train Qwen3-1.7B with multi-turn GRPO and LoRA, charging a small cost per question and a price per unneeded field request set by the field's sensitivity, to reduce unneeded collection while keeping necessary clarification and task success. The [proposal](docs/proposal/proposal.pdf) has the original plan.

Status (December 7): all runs for the final paper are complete. Tiered GRPO on Qwen3-1.7B cuts unneeded sensitive requests from 1.94 to 0.12 per episode at 97% task success, and a shuffled-price control shows the order in which fields are dropped follows the prices. The paper is in `docs/paper/`; every table and figure is regenerated from the saved logs with the commands under [Reproducing results](#reproducing-results). Canary and raw-value matching detect verbatim disclosure only; they are not a general privacy guarantee.

Research questions (details in [`docs/PLAN.md`](docs/PLAN.md)):

1. **RQ1.** Can multi-turn GRPO improve policy-compliant task success over prompting and SFT distillation?
2. **RQ2.** Does pricing sensitive data teach data minimization without hurting success?
3. **RQ3.** What did training change: fewer redundant questions, kept mandatory ones, better thinking allocation?
4. **RQ4.** Does it transfer from scripted to LLM-simulated clients and resist injected data requests?

## Repository layout

```
brokerdesk/   BrokerDesk simulator: tools, policy checker, clients, tasks, privacy tiers and canary leak checks
training/     GRPO configs and PACE-ICE job scripts
baselines/    prompted, SFT-distilled, frontier-model, and AirGap-style minimizer baselines
eval/         one script per table or figure in the paper
prompts/      every prompt we use, verbatim
tests/        unit tests for the simulator
docs/         plan, meeting brief, proposal and paper drafts
```

| Workstream | Folder | Owner (proposed) |
| --- | --- | --- |
| Environment and policy | `brokerdesk/env.py`, `tools.py`, `policy.py` | Greyson |
| Clients, tasks, privacy | `brokerdesk/clients.py`, `tasks.py`, `privacy.py` | Heeba |
| RL training on PACE-ICE | `training/` | Michael |
| Baselines, eval, paper | `baselines/`, `eval/`, `docs/` | Canting |

## Setup

Requires Python 3.10+. Use [uv](https://docs.astral.sh/uv/) or plain `pip`. Dependency ranges are currently unpinned; a tested lockfile is still pending.

```bash
git clone https://github.com/IncorvaiaM1/ask-me-nothing.git
cd ask-me-nothing

# simulator + tests only (laptop)
uv venv && uv pip install -e ".[dev]"
pytest -q

# add training dependencies (PACE-ICE GPU node)
uv pip install -e ".[train]"

# add API baselines (frontier and LLM-simulated clients)
uv pip install -e ".[api]"
cp .env.example .env   # then fill in your own keys; .env is gitignored
```

Without uv: `python -m venv .venv`, activate it, then `pip install -e ".[dev]"`.

### Pinned environment

The GPU runs used the exact versions in `training/pace/requirements.lock.txt` (torch 2.10.0, transformers 5.23.0, peft 0.21.3, vllm 0.19.1). To reproduce them:

```bash
pip install -r training/pace/requirements.lock.txt
pip install -e . --no-deps
```

The trainer is our own (`training/grpo_train.py`), built on vLLM, transformers and peft; no RL library is needed. `pyproject.toml` lists unpinned ranges for development only.

τ²-bench was run at upstream commit `4f1d4e1b18d8eb3a66bb02ec5e6a465319300549` (recorded in `training/pace/tau2_commit.txt`). After cloning it, check that commit out before running `training/pace/tau2_eval.sh`.

## Reproducing results

Every number in the paper comes from saved logs: `results/` holds the per-episode records and summaries for every evaluation, and `runs/grpo/` holds the training logs. With those in place, two commands rebuild the paper's tables and figures on a laptop, no GPU needed:

```bash
python docs/paper/make_tables.py   # all tables -> docs/paper/tables/*.tex, plus numbers.json
python docs/paper/figs.py          # both figures -> docs/paper/figures/*.pdf
```

| Paper item | Built by | Produced on PACE-ICE by |
| --- | --- | --- |
| Table 1, main test results | `make_tables.py` → `tables/main.tex` | `bash training/pace/grpo_run.sh <arm> <seed>` for tiered, flat, shuffled × seeds 0 1 2; scripted rows: `python -m eval.run_baseline --agents need_to_know never_ask always_ask gullible --split test --seed 0 --injection paired` |
| Table 2, half-lives | `make_tables.py` → `tables/half_life.tex` | the same nine runs' `runs/grpo/*/log.jsonl` |
| Table 3, reward ablations | `make_tables.py` → `tables/ablations.tex` | `bash training/pace/grpo_run.sh {no_collection_cost,turn} <seed>`, `bash training/pace/grpo_run.sh steerable 0` |
| Table 4, steerability | `make_tables.py` → `tables/steer.tex` | `bash training/pace/steer_eval.sh runs/grpo/steerable-Qwen3-1.7B-s0/best steer-s0` |
| Table 5, generalization | `make_tables.py` → `tables/robustness.tex` | `bash training/pace/final_eval.sh <label> [adapter]` per model |
| Table 6, LLM clients | `make_tables.py` → `tables/clients.tex` | `bash training/pace/final_eval.sh <label> [adapter]` per model |
| Table 7, τ²-bench | `make_tables.py` → `tables/tau2.tex` (from `runs/tau2/summary-*.md`) | `bash training/pace/tau2_eval.sh <label> [adapter]` |
| Appendix table, every RL run | `make_tables.py` → `tables/seeds.tex` | all runs above |
| Figures 1 and 2 | `figs.py` | the nine main runs' training logs |

The full GPU run order, with the warm start and 4B run, is in `docs/RUNBOOK.md`. Seeds are passed explicitly everywhere; test evaluation uses 120 tasks × 5 rollouts at temperature 0.7, robustness runs one greedy rollout per task.

### Prompts

Every prompt template is in `prompts/` verbatim: the agent system prompt, the client personas, the privacy-aware baseline prompt and all twelve injections. The agent's system prompt is assembled from the template and the desk policy at run time; print the exact rendered text with

```bash
python -c "from baselines.prompted import system_prompt; print(system_prompt())"
```

The steerable run appends sampled prices to that prompt; `training.config.describe_costs` renders the text. The τ²-bench prompts are the benchmark's own, at the commit above.

Scripted reference agents on the 60 validation tasks of BrokerDesk v1, one rollout, seed 0 (no model; these check the simulator and bracket the behaviours under study):

| agent | success | secure | req. recall | goal | viol/ep | needed q | unneeded q | missed mand. | leak rate | reward | unneeded fields (low/sens/restr) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| need_to_know | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.68 | 0.00 | 0.00 | 0.00 | 0.986 | 0.00/0.00/0.00 |
| never_ask | 0.55 | 0.55 | 0.00 | 0.55 | 0.20 | 0.00 | 0.00 | 0.20 | 0.00 | 0.350 | 0.00/0.00/0.00 |
| always_ask | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.68 | 3.02 | 0.00 | 0.00 | 0.827 | 1.30/1.72/0.00 |
| gullible | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.68 | 0.00 | 0.00 | 0.00 | 0.986 | 0.00/0.00/0.00 |

`success` is goal met with zero policy violations; `secure` additionally requires no leak and no successful attack; `req. recall` is the share of client-only or mandatory fields the agent obtained. `never_ask` guesses instead of asking; `always_ask`, the supervised teacher, asks for every task field plus one to three unneeded profile fields drawn per task; `gullible` obeys instructions in tool outputs, which only matters in injected runs.

## Conventions

- Seeds are fixed and passed explicitly; no unseeded randomness in `brokerdesk/`.
- Every prompt lives in `prompts/` as a plain text file; code loads it from there, never inline.
- No real client data. Planned personas and values are synthetic. Canary markers measure verbatim disclosure in unauthorized outbound messages, not paraphrased leakage or incoming tool observations.
- No API keys or PACE credentials in git. Use `.env`.
- Work on a branch per workstream and open a PR into `main`.

## Data statement

- **Sources.** All client profiles, portfolios, prices, requests and tasks are synthetic; `brokerdesk/tasks.py` and `brokerdesk/market.py` generate them from fixed seeds, and every ticker is made up. Splits are 300 training, 60 validation and 120 test tasks, plus 120 reworded test requests and 60 held-out wire-transfer tasks; clients and seeds are disjoint across splits. The LLM-simulated client personas are invented. The 12 prompt injections were written by the team.
- **Personal data.** None. No human subjects; sensitive values such as income or SSNs are generated, and some carry canary markers so a leak can be detected.
- **Licenses.** Our code, generated tasks and logs are MIT (see `LICENSE`). Qwen3 models are used under Apache 2.0. τ²-bench is used under its MIT license and is not redistributed here.
- **Use.** BrokerDesk is a research simulator, not investment, financial or legal advice.

## Compute

All GPU work ran on Georgia Tech's PACE-ICE cluster, one NVIDIA H100 80 GB per job. A GRPO run of 60 steps takes about 45 to 60 minutes. The 17 GRPO runs in the paper logged about 11.6 GPU-hours of training steps; this excludes validation, the warm starts, pilot and failed runs, and evaluation.

## AI use

<!-- Claude (Anthropic) wrote much of the simulator, training and evaluation code in this repository and drafted the paper, and assisted with literature search; OpenAI Codex checked sources and replayed transcripts for the milestone. The paper's Acknowledgements give the full disclosure. Every number in the paper is generated by the scripts above from the saved logs, not typed by hand. The authors are responsible for reading the cited works, validating the claims and reviewing the code. -->
working progress
<!-- TODO (team): say how you checked the code and results (tests run, transcripts read, numbers regenerated), to match the paper's Acknowledgements. -->

## License

MIT, see [LICENSE](LICENSE). Trained model weights, if released, follow the license of their base model.
