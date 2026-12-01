# Poster (updated November 30, 2026)

`ask-me-nothing-poster-updated.pptx` is the editable revision and
`ask-me-nothing-poster-updated.pdf` is the 48 x 36 inch print export.
The original poster remains as the layout template and earlier snapshot.

The revision uses all three training seeds for tiered, flat and shuffled rewards.
It updates the results table and author list, replaces planned extensions with
completed ablations and transfer results, and states the limits of the findings.
Main results use 120 tasks with five rollouts per task. Transfer and ablation
results shown in the extension panel use training seed 0. LLM-client tests use
120 tasks per persona and one rollout per task; unseen wires use 60 tasks.

## Build

Requires Node.js and `@oai/artifact-tool` from the Codex bundled runtime, plus
Python 3.10+. `build.js` uses the original editable PPTX as its layout template.
It preserves the existing three-seed figure images and editable result tables.

```bash
node docs/poster/build.js
```

The builder locates the default Codex runtime on macOS. To use another runtime,
set `ARTIFACT_TOOL_MODULE_DIR` to its `@oai/artifact-tool` package directory and
optionally set `PYTHON` to the desired Python executable. An optional positional
argument selects the output PPTX path. The original template is never overwritten.

The builder recalculates numbers from `results/*.summary.json` and local
`runs/grpo/*/log.jsonl` when the training logs are available. Otherwise it uses
`poster-data.json`, the committed November 30 snapshot. Training logs are
ignored by git. Recompute the snapshot explicitly with:

```bash
python3 docs/poster/sync_data.py > /tmp/poster-data.json
```

To regenerate chart PNGs when training logs are present, install Matplotlib in
your analysis environment and run `python3 docs/poster/poster_figs.py`.
Rebuilding the PPTX retains the template's existing chart images. To incorporate
new chart PNGs, the builder replaces those images when `UPDATE_POSTER_FIGURES=1`.

To export the updated PPTX to PDF, use PowerPoint or LibreOffice:

```bash
soffice --headless --convert-to pdf --outdir docs/poster docs/poster/ask-me-nothing-poster-updated.pptx
```

Review the exported PDF before printing. The November 30 deliverables were
exported through LibreOffice and visually checked as a single landscape page.
