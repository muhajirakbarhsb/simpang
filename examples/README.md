# Examples

`assistant/` is a small, made-up office-assistant tool list with 16 hand-labelled Indonesian, English and mixed
prompts. It shows the dataset format only; it is **not** the evaluation set (that one lives in `evals/` and needs
200+ human-checked prompts).

```bash
simpang tools examples/assistant/tools.yaml
simpang dataset validate examples/assistant/sample.jsonl --tools examples/assistant/tools.yaml
simpang dataset export examples/assistant/sample.jsonl --tools examples/assistant/tools.yaml -o /tmp/systemone.jsonl
```

## Record format (JSON Lines)

| Field | Meaning |
|---|---|
| `state` | The user's message (optionally with short prior context) |
| `label` | The correct option: a tool name, `none` (no tool needed) or `clarify` (ask first) |
| `label_source` | `human`, `trace`, `synthetic_reviewed` or `synthetic_unreviewed`; test examples must be `human` or `trace` |
| `lang` | `id`, `en` or `mixed` |
| `split` | `train`, `validation` or `test` (assigned by `simpang dataset split`; test examples never move) |
| `tags` | e.g. `ambiguous`, `informal`, `multi-intent`, `typo` |
| `note` | Why the label is what it is, for reviewers |

For a multi-step request the label is the **first** tool to call.
