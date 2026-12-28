# simpang

**An open-source studio for decision models.** Every message an agent receives arrives at a *simpang*
(Indonesian for "junction"): which tool, no tool, or ask for clarification? simpang helps you pick, test and tune the
small decision model that answers that question quickly, cheaply and measurably, without memorising each model's
quirks.

> Status: **stage 0 (proof)**. No release yet. See the [PRD](docs/PRD.md) (in Indonesian).

## The core idea: model profiles

Decision models (with `choice`, `noul` and `score` questions) look alike from the outside, but their option limits,
context length, tuning method and the meaning of their confidence scores differ. simpang records all of this in a
**model profile** (`profiles/*.yaml`): the model's characteristics plus rules that `block`, `warn` or `suggest`, each
with a reason and a source. The UI, the preflight check and training read the same profile, so a wrong configuration
is refused **before a GPU spins up**.

Initial profiles: Nemotron 3.5 Decision 8B, Kev, Laya.

## Flow

1. Connect an MCP URL, a YAML tool list or agent traces (tools are only read, never executed).
2. Pick a model by option count, input length and available GPU.
3. Prepare data: an LLM drafts scenarios, a human approves, edits or drops the labels.
4. Measure the base model, and stop there if it already meets the target.
5. Train once the preflight check passes.
6. Compare before and after, then export or serve an endpoint.

Routing datasets always include "no tool needed" and "needs clarification" options, so the model is never forced to
pick a tool for every message. The primary examples are Indonesian and mixed-language prompts.

## Layout

| Folder | Contents |
|---|---|
| `docs/` | PRD and design notes |
| `profiles/` | Model profiles (YAML) |
| `src/simpang/` | Python package: profile loader and preflight check; later CLI, data and evaluation |
| `adapters/` | Per-model training and inference adapters |
| `worker/` | Data, evaluation and training jobs |
| `apps/api/`, `apps/ui/` | Studio API and UI (stage 2) |
| `evals/` | Indonesian routing test set and reports |
| `tests/` | Tests |

## Getting started (dev)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
simpang check profiles/nemotron-3.5-decision-8b.yaml --precision nvfp4 --vram 16
```

```
[BLOCK  ] Train from the BF16 checkpoint, then quantize after training.
[BLOCK  ] Training needs a GPU with more than 18 GiB.
[SUGGEST] Default to accuracy mode and fit the confidence threshold on validation data.

Nemotron 3.5 Decision 8B: BLOCKED (3 findings)
```

## Roadmap

| Stage | Deliverable |
|---|---|
| 0. Proof | CLI, test set, Nemotron base-model score |
| 1. Tuning | Nemotron training, before/after report |
| 2. Studio v0.1 | UI from MCP import to comparison, three model profiles |
| 3. Studio v0.2 | Kev and Laya training, layer map, Langfuse trace import |

## License

Code: [Apache-2.0](LICENSE). Model weights keep their own licenses.
