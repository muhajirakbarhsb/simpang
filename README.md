# simpang

**Turn your MCP tools into a small, measured router.**

Every message an agent receives arrives at a *simpang* (Indonesian for "junction"): which tool, no tool, or ask for
clarification? Most agents answer that with a big LLM on every turn. simpang finds out, with numbers, whether a small
decision model can do it instead, faster and cheaper, and builds that router for you:

1. **Point it at your MCP server** (or a YAML tool list, or agent traces). Tools are only read, never executed.
2. **Get a routing dataset** drafted from your tools and reviewed by a human, always including *no tool needed* and
   *needs clarification*.
3. **Measure** small decision models against your current big-LLM router on a held-out test set: accuracy per tool,
   confidence intervals, latency and cost.
4. **Tune only if it pays off.** If the base model already meets your target, simpang tells you to stop.
5. **Ship the router** as an endpoint, in one of two modes:
   - **router**: the small model picks the tool; below a confidence threshold it falls back to your LLM;
   - **pre-selector**: the small model picks the top-k tools and your LLM decides among that short list (safer, and
     it cuts prompt tokens even when the LLM was already accurate).

> Status: **stage 0 (proof)**. No release yet. See the [PRD](docs/PRD.md) (in Indonesian).

## Why not just a fine-tuning tool?

Fine-tuning tools such as Unsloth or NeMo AutoModel answer *"how do I train this model faster?"*. simpang answers
*"which tool should my agent call, and can a small model do it as well as my LLM?"*. Training is one step, and
simpang is happy to use those tools as its engines.

| | Fine-tuning tools | simpang |
|---|---|---|
| You bring | A prepared dataset | Your MCP tools |
| You get | Weights or an adapter | A router, plus evidence it is good enough |
| Evaluation | Up to you | The core: held-out set, confidence intervals, per-tool accuracy, *no tool* cases, option-order effects, threshold sweep, comparison with a big LLM |
| When the base model is already good | Trains anyway | Stops, no GPU spent |
| Model quirks | Generic | Per-model profiles catch them before a GPU spins up (e.g. Kev must start from its released checkpoint, Nemotron cannot train from NVFP4, Laya has no LoRA path) |

The hard part of tool routing is rarely the training run. It is the dataset, and knowing whether the result is real
or noise.

### Related projects

| Project | What it does | How simpang differs |
|---|---|---|
| [llama-mcp-router](https://github.com/u9401066/llama-mcp-router) | Sends a llama.cpp model only the tools a request needs; pluggable selectors (Laya, BM25) | simpang measures and tunes the selector; it can export one for routers like this |
| [MCPTune](https://pypi.org/project/mcptune/) | Fine-tunes a small generative LM to call one MCP server's tools | simpang uses non-generative decision models and puts evaluation first |
| [MCP Semantic Tool Routing Benchmark](https://github.com/amrittmishra/mcp-semantic-tool-routing-benchmark) | Embedding-based routing benchmark on synthetic servers | simpang builds the dataset from *your* tools, starting with Indonesian |
| [Switchcraft](https://www.alphaxiv.org/abs/2605.07112.md) | Small router that picks which LLM runs a tool call | simpang picks the tool, not the model |
| [LiveMCPBench](https://arxiv.org/pdf/2508.01780), [RAG-MCP](https://arxiv.org/pdf/2505.03275) | Benchmarks and retrieval-first tool selection | Research references for simpang's evaluation |

One data point shapes the plan: llama-mcp-router reports that a 27B model given all 41 tools already chose correctly
96% of the time, while pre-selection cut prompt tokens by 73%. So simpang reports **cost and latency as first-class
results**, not only accuracy.

## Scope: small decision models only

simpang targets **small, non-generative decision models** (at most 10B parameters per variant) that return a
probability for every option in one pass, using `choice`, `noul` (yes/no) and `score` questions. The profile loader
refuses anything larger. Hosted-only models and big LLMs appear only as baselines.

| Profile | Status | Variants | License |
|---|---|---|---|
| Nemotron 3.5 Decision 8B | tunable (LoRA) | 8.49B | not stated in the sources read |
| Kev | tunable (LoRA + pointer head) | 0.8B, 4B, 9B | Apache-2.0 |
| Laya | tunable (full fine-tune; vega head) | 322M multilingual, 421M, vega 0.8B | Apache-2.0 |
| Clef-flash | evaluation only | 9B | Apache-2.0 |

Each **model profile** (`profiles/*.yaml`) records a model's limits and rules that `block`, `warn` or `suggest`, each
with a source. Claims not yet confirmed in a primary source are marked `unverified` and can never block a job.

The first benchmark is **Indonesian and mixed-language** tool routing, where no public test set exists yet.

## Layout

| Folder | Contents |
|---|---|
| `docs/` | PRD and design notes |
| `examples/` | A sample tool list and labelled prompts showing the dataset format |
| `profiles/` | Model profiles (YAML) |
| `src/simpang/` | Python package: profiles + preflight check, MCP tool import, routing dataset, `simpang eval` and routers |
| `adapters/` | Per-model inference and training adapters (may wrap Unsloth, NeMo AutoModel or the model's own recipe) |
| `worker/` | Data, evaluation and training jobs |
| `apps/api/`, `apps/ui/` | Studio API and UI (stage 3) |
| `evals/` | Indonesian routing test set and reports |
| `tests/` | Tests |

## Getting started (dev)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
simpang check profiles/nemotron-3.5-decision-8b.yaml --precision nvfp4 --method lora --vram 16

# list an MCP server's tools (tools/list only; tools are never called)
simpang tools https://mcp.deepwiki.com/mcp --server deepwiki -o tools.yaml
# token for private servers: export SIMPANG_MCP_TOKEN=...  (never logged or saved)

# validate, split and export a routing dataset (see examples/README.md for the format)
simpang dataset validate examples/assistant/sample.jsonl --tools examples/assistant/tools.yaml
simpang dataset export examples/assistant/sample.jsonl --tools examples/assistant/tools.yaml -o systemone.jsonl

# compare routers on the same test set (accuracy with 95% CI, no-tool / clarify, option-order flips,
# latency, cost, confidence threshold sweep); --shuffle N adds runs with shuffled option order
simpang eval examples/assistant/sample.jsonl --tools examples/assistant/tools.yaml \
  --router keyword --router laya:multilingual --router claude --shuffle 1 -o report.md
```

Routers: `keyword` (no-dependency floor), `laya[:multilingual|english]` (`pip install "simpang[laya]"`, runs on a
laptop), `claude[:model-id]` (`pip install "simpang[claude]"`, credentials from `ANTHROPIC_API_KEY` or an
`ant auth login` profile; default `claude-opus-5-5` at low effort, answers constrained to the option ids). Datasets
can be in any language: `lang` takes a BCP-47 code (`id`, `en`, `ms`, `jv`, ...) or `mixed`, and the report splits
accuracy per language.

```
[BLOCK  ] Quantized checkpoints stop at setup. Post-train the BF16 checkpoint and quantize afterwards.
[BLOCK  ] LoRA training peaked at about 18 GiB on one GPU with short prompts.

Nemotron 3.5 Decision 8B: BLOCKED (2 findings)
```

## Roadmap

Evaluation comes first: it is useful on its own, even if no model is ever tuned.

| Stage | Deliverable | Go on when |
|---|---|---|
| 0. Measure | MCP import, Indonesian routing test set (200+ human-checked prompts), `simpang eval`: small models vs a big LLM on accuracy, latency and cost | There is a clear gap worth closing |
| 1. Tune | Nemotron and Kev tuning through adapters, before/after report with confidence intervals | The gain beats the margin of error |
| 2. Router | Serve the tuned model as a router endpoint with LLM fallback under a confidence threshold | Someone else installs it from this README |
| 3. Studio | UI from MCP import to comparison, Laya, layer map, Langfuse trace import | Users or contributors beyond the author |

## License

Code: [Apache-2.0](LICENSE). Model weights keep their own licenses.
