# Model profiles

simpang covers **small decision models only**: non-generative models that return a probability for each option of a
`choice`, `noul` or `score` question, with every variant at or below **10B parameters**. The loader refuses a profile
with a larger variant (so Kev-27B and Clef 27B are not here). Hosted-only models (Jev) and large LLMs appear only as
baselines in evaluation reports.

One YAML file per model. The schema is simpang's proposal, **not** an official format from the model makers.

- Every rule has a `source`; claims we could not confirm in a primary source go in `unverified` or carry
  `verified: false`. **An unverified rule may warn or suggest, never block.**
- Every profile has a `checked` date, because these models change quickly.
- Rule levels: `block` (the job is refused), `warn` (allowed, shown), `suggest` (a hint).
- `when` expressions are comparisons and boolean logic over: `precision`, `vram_gib`, `options`, `context_tokens`,
  `server`, `method`, `variant`. Nothing else is allowed (rules are data, never code).

| Profile | Status | Variants (params) | License |
|---|---|---|---|
| nemotron-3.5-decision-8b | tunable | 8.49B | not stated in sources read |
| kev | tunable | 0.8B, 4B, 9B | Apache-2.0 |
| laya | tunable | 322M multilingual, 421M, vega 0.8B | Apache-2.0 |
| clef-flash | eval only | 9B | Apache-2.0 |
