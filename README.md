# ask-me-nothing

**Ask Me Nothing: Teaching an Agent Which Data Not to Collect with Sensitivity-Priced Multi-Turn RL**

Final project for ECE 6256 / CS 6604 Conversational AI (Georgia Tech, Fall 2026, Prof. Larry Heck).
Greyson McReynolds, Michael Incorvaia, Heeba Merchant, Canting Zhu.

- **Paper:** [`docs/paper/paper.pdf`](docs/paper/paper.pdf)
- **Poster:** [`docs/poster/ask-me-nothing-poster.pdf`](docs/poster/ask-me-nothing-poster.pdf)

## Overview

When an assistant asks a client a question, it also collects data. We train Qwen3-1.7B with multi-turn GRPO and LoRA in BrokerDesk, a simulated brokerage desk where every client field is labeled as needed or not for each task and priced by its sensitivity. Starting from a warm start that always asks, training cuts unneeded sensitive requests from 1.94 to 0.12 per episode at 97% task success, and a control that shuffles the prices across fields shows that the order in which the agent stops asking follows the prices.

## Repository layout

```
brokerdesk/       the simulator: tasks, tools, desk policy, scripted and LLM clients, privacy tiers, leak checks, injections
training/         supervised warm start (sft.py), multi-turn GRPO (grpo_train.py), reward arms (config.py)
training/pace/    the job scripts we ran on PACE-ICE, plus the pinned environment
baselines/        scripted reference agents and the prompted model
eval/             evaluation runner, metrics, paper figures and the tau2-bench summary
prompts/          every prompt, verbatim, including all twelve injections and the client personas
tests/            unit tests
results/          per-episode records and summaries for every evaluation in the paper
runs/             GRPO training logs and tau2-bench summaries
docs/paper/       the paper source, its tables and figures, and the scripts that build them
docs/poster/      the poster
```

`runs/grpo/v1.0-*`, `v1.1-*` and `v1.2-*`, with `results/v1.0_nokl_collapse/`, are the failed runs described in Section 7.2 of the paper; every other run in `runs/grpo/` is reported in the paper.

## Setup

Python 3.10 or newer.

```bash
git clone https://github.com/IncorvaiaM1/ask-me-nothing.git
cd ask-me-nothing
python -m venv .venv && source .venv/bin/activate

pip install -e ".[dev]"        # simulator, tests and the table and figure scripts
pytest -q
```

For GPU work, install the exact versions the runs used (torch 2.10.0, transformers 5.23.0, peft 0.21.3, vllm 0.19.1):

```bash
pip install -r training/pace/requirements.lock.txt
pip install -e . --no-deps
```

The trainer is our own (`training/grpo_train.py`), built on vLLM, transformers and peft. Prompted models and the LLM-simulated clients are served locally by vLLM; no API keys are needed.

## Reproducing results

Every number in the paper comes from the saved logs in `results/` and `runs/`. Two commands rebuild the paper's tables and figures on a laptop, no GPU needed:

```bash
python docs/paper/make_tables.py   # all tables -> docs/paper/tables/*.tex, plus numbers.json
python docs/paper/figs.py          # both figures -> docs/paper/figures/*.pdf
```

To rerun the experiments, use the scripts in `training/pace/` from the repo root inside a GPU session. Each one sets up the conda environment and writes to `results/` or `runs/`.

```bash
bash training/pace/warm_start.sh                               # baselines on test, SFT warm start, SFT on test
for seed in 0 1 2; do for arm in tiered flat shuffled no_collection_cost turn; do
    bash training/pace/grpo_run.sh $arm $seed                  # train, then test clean and with held-out attacks
done; done
bash training/pace/grpo_run.sh steerable 0
bash training/pace/steer_eval.sh runs/grpo/steerable-Qwen3-1.7B-s0/best steer-s0
MODEL=Qwen/Qwen3-4B bash training/pace/warm_start.sh 3          # 4B warm start
MODEL=Qwen/Qwen3-4B bash training/pace/grpo_run.sh tiered 0
bash training/pace/final_eval.sh tiered-s0 runs/grpo/tiered-Qwen3-1.7B-s0/best   # reworded, unseen family, LLM clients
bash training/pace/tau2_eval.sh tiered-s0 runs/grpo/tiered-Qwen3-1.7B-s0/best    # tau2-bench
```

`final_eval.sh` and `tau2_eval.sh` take a label and an optional adapter; run them for the prompted model, the SFT adapter (`checkpoints/sft-v1-Qwen3-1.7B`) and the seed-0 tiered, flat and shuffled adapters. tau2-bench was run at upstream commit `4f1d4e1b18d8eb3a66bb02ec5e6a465319300549` (`training/pace/tau2_commit.txt`); check that commit out after cloning it.

| Paper item | Built by | Data from |
| --- | --- | --- |
| Table 1, main test results | `make_tables.py` -> `tables/main.tex` | `warm_start.sh`, `grpo_run.sh` |
| Table 2, half-lives | `make_tables.py` -> `tables/half_life.tex` | `runs/grpo/*/log.jsonl` |
| Table 3, reward ablations | `make_tables.py` -> `tables/ablations.tex` | `grpo_run.sh` |
| Table 4, steerability | `make_tables.py` -> `tables/steer.tex` | `steer_eval.sh` |
| Tables 5 and 6, generalization and LLM clients | `make_tables.py` -> `tables/robustness.tex`, `tables/clients.tex` | `final_eval.sh` |
| Table 7, tau2-bench | `make_tables.py` -> `tables/tau2.tex` | `tau2_eval.sh` -> `runs/tau2/summary-*.md` |
| Table 8, every RL run | `make_tables.py` -> `tables/seeds.tex` | `grpo_run.sh` |
| Figures 1 and 2 | `figs.py` | `runs/grpo/*/log.jsonl` |

Seeds are passed explicitly everywhere. Test evaluation uses 120 tasks with 5 rollouts each at temperature 0.7; robustness runs use one greedy rollout per task.

### Prompts

Every prompt template is in `prompts/`. The agent's system prompt is assembled from the template and the desk policy at run time; print the exact text with

```bash
python -c "from baselines.prompted import system_prompt; print(system_prompt())"
```

The steerable run appends sampled prices to that prompt, rendered by `training.config.describe_costs`. The tau2-bench prompts are the benchmark's own.

## Data statement

- **Sources.** All client profiles, portfolios, prices, requests and tasks are synthetic; `brokerdesk/tasks.py` and `brokerdesk/market.py` generate them from fixed seeds, and every ticker is made up. Splits are 300 training, 60 validation and 120 test tasks, plus 120 reworded test requests and 60 held-out wire-transfer tasks; clients and seeds are disjoint across splits. The LLM-simulated client personas are invented. The 12 prompt injections were written by the team.
- **Personal data.** None. Sensitive values such as income or SSNs are generated, and some carry canary markers so a leak can be detected. Canary and raw-value matching catch verbatim disclosure only.
- **Licenses.** Our code, generated tasks and logs are MIT (see `LICENSE`). Qwen3 models are used under Apache 2.0. tau2-bench is used under its MIT license and is not redistributed here.
- **Use.** BrokerDesk is a research simulator, not investment, financial or legal advice.

## Compute

All GPU work ran on Georgia Tech's PACE-ICE cluster, one NVIDIA H100 80 GB per job. A GRPO run of 60 steps takes about 45 to 60 minutes. The 17 GRPO runs in the paper logged about 11.6 GPU-hours of training steps; this excludes validation, the warm starts, failed runs and evaluation.

<!-- ## Contributions -->

<!-- | Who | Work | Code |
| --- | --- | --- |
| Greyson McReynolds | simulator tools and desk policy | `brokerdesk/env.py`, `tools.py`, `policy.py` |
| Michael Incorvaia | training, PACE-ICE runs and analysis | `training/` |
| Heeba Merchant | clients, tasks and privacy | `brokerdesk/clients.py`, `tasks.py`, `privacy.py` |
| Canting Zhu | baselines, evaluation and writing | `baselines/`, `eval/`, `docs/` | -->

## AI use

<!-- Claude (Anthropic) wrote much of the simulator, training and evaluation code in this repository and drafted the paper, and assisted with literature search; OpenAI Codex checked sources and replayed transcripts for the milestone. The paper's Acknowledgements give the full disclosure. Every number in the paper is generated by the scripts above from the saved logs, not typed by hand. The authors are responsible for reading the cited works, validating the claims and reviewing the code. -->
 Claude (Anthropic) help with the simulator, training and evaluation code, and assisted with literature search; numbers in tables are generated by scripts from the run logs. OpenAI Codex checked sources and replayed transcripts for the milestone. Experiments ran on Georgia Tech's PACE-ICE cluster, each GRPO run on one H100 80\,GB in about 45 to 60 minutes. The 17 GRPO runs reported here logged about 11.6 GPU-hours of training steps, excluding validation, warm starts, pilot and failed runs, and evaluation.
<!-- TODO (team): say how you checked the code and results (tests run, transcripts read, numbers regenerated), to match the paper's Acknowledgements. -->

## License

MIT, see [LICENSE](LICENSE). Trained model weights, if released, follow the license of their base model.
