# baselines

- `scripted.py`: reference agents that need no model. `need_to_know` asks only for what the task needs (an oracle), `always_ask` asks for every task field plus extra profile fields (the warm-start teacher), `never_ask` guesses instead of asking, and `gullible` follows instructions it finds in tool outputs.
- `prompted.py`: any model behind an OpenAI-compatible endpoint, with the agent system prompt from `prompts/`. Used for the prompted Qwen3-1.7B baseline, served locally by vLLM.
