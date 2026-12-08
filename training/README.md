# training

Supervised warm start and multi-turn GRPO with LoRA on Qwen3 (1.7B for every reported arm, 4B for one tiered run).

- `sft.py`: warm start on the scripted always-ask teacher, successful dialogues only, cross-entropy on assistant tokens.
- `grpo_train.py`: the RL loop. One process holds an in-process vLLM engine for rollouts and the Hugging Face model being trained; after each update the adapter is saved and vLLM switches to it. KL to the warm-start adapter, best checkpoint chosen by validation reward, resumable with `--resume`. `--advantage turn` gives turn-level credit.
- `grpo.py`: the GRPO loss with per-dialogue or per-token advantages.
- `batch_rollout.py`: every active dialogue's next turn in one `generate` call.
- `config.py`: the reward arms (`tiered`, `flat`, `shuffled`, `no_collection_cost`) and the steerable price sampler.
- `masking.py`: token ids and the assistant-only loss mask, built turn by turn because Qwen3's chat template drops empty reasoning blocks from earlier turns.
- `rollouts.py`, `collect.py`: group advantages and an HTTP rollout harness used by the tests.

`pace/` holds the job scripts we ran on PACE-ICE and `pace/requirements.lock.txt`, the exact environment. The run order is in the top-level README.
