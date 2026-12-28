# Model profiles

One YAML file per model. The schema is simpang's proposal, **not** an official format from the model makers. Every
limit and rule needs a `source`, and every profile a `checked` date, because these models change quickly.

Rule levels: `block` (the job is refused), `warn` (allowed, shown to the user), `suggest` (a hint).
`when` expressions are comparisons and boolean logic over: `precision`, `vram_gib`, `options`, `context_tokens`,
`server`, `method`. Nothing else is allowed (rules are data, never code).
