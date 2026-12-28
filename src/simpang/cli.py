"""simpang CLI.

  simpang check <profile> [--precision ..] [--vram ..] ...   preflight a job against a model profile
  simpang tools <mcp-url|file> [-o tools.yaml]                 list an agent's tools (never calls them)
  simpang dataset validate <data.jsonl> --tools tools.yaml     check labels, splits and coverage
  simpang dataset split <data.jsonl> --tools tools.yaml        assign train/validation/test (stratified)
  simpang dataset export <data.jsonl> --tools tools.yaml -o out.jsonl   System One records
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from simpang import dataset, tools
from simpang.profile import check, load_profile


def _load_tools(src: str, server: str | None = None) -> tools.ToolSet:
    if src.startswith(("http://", "https://")):
        return tools.from_mcp(src, server=server)
    return tools.from_file(src, server=server)


def cmd_check(a: argparse.Namespace) -> int:
    profile = load_profile(a.profile)
    keys = ("precision", "vram_gib", "options", "context_tokens", "server", "method", "variant")
    findings = check(profile, **{k: getattr(a, k) for k in keys if getattr(a, k) is not None})
    for f in findings:
        tag = "" if f.verified else " (unverified)"
        print(f"[{f.level.upper():7}] {f.message}{tag}\n          {f.source}")
    blocked = any(f.level == "block" for f in findings)
    print(f"\n{profile.name}: {'BLOCKED' if blocked else 'OK'} ({len(findings)} findings)")
    return 1 if blocked else 0


def cmd_tools(a: argparse.Namespace) -> int:
    ts = _load_tools(a.source, a.server)
    for t in ts.tools:
        desc = t.description.splitlines()[0] if t.description else ""
        print(f"{t.option_id:40} {desc[:80]}")
    print(f"\n{len(ts.tools)} tools (+ {', '.join(dataset.SPECIAL)} options) from {ts.source}")
    if a.output:
        tools.save(ts, a.output)
        print(f"saved to {a.output}")
    return 0


def cmd_dataset(a: argparse.Namespace) -> int:
    ts = _load_tools(a.tools)
    examples = dataset.load(a.data)
    if a.action == "validate":
        problems = dataset.validate(examples, ts)
        for p in problems:
            print(f"[{p.level.upper():5}] {p.id}: {p.message}")
        counts = Counter(e.label for e in examples)
        splits = Counter(e.split or "unassigned" for e in examples)
        print(f"\n{len(examples)} examples · {len(counts)} labels used of {len(dataset.options(ts))} options")
        print("splits: " + ", ".join(f"{k} {v}" for k, v in sorted(splits.items())))
        print("langs: " + ", ".join(f"{k} {v}" for k, v in Counter(e.lang for e in examples).items()))
        unused = [o for o in dataset.options(ts) if o not in counts]
        if unused:
            print("options with no example: " + ", ".join(unused))
        return 1 if any(p.level == "error" for p in problems) else 0
    if a.action == "split":
        dataset.dump(dataset.split(examples, test=a.test, validation=a.validation), a.output or a.data)
        print(f"splits written to {a.output or a.data}")
        return 0
    if a.action == "export":
        chosen = [e for e in examples if a.split is None or e.split == a.split]
        n = dataset.export_system_one(chosen, ts, a.output)
        print(f"{n} System One records written to {a.output}")
        return 0
    return 2


def cmd_eval(a: argparse.Namespace) -> int:
    from simpang import eval as ev
    from simpang.routers import get_router

    ts = _load_tools(a.tools)
    examples = dataset.load(a.data)
    if a.split:
        examples = [e for e in examples if e.split == a.split]
    if a.limit:
        examples = examples[: a.limit]
    if not examples:
        print("no examples to evaluate (check --split)")
        return 2
    summaries, all_rows = [], {}
    for spec in a.router:
        router = get_router(spec)
        print(f"evaluating {router.name} on {len(examples)} examples x {a.shuffle + 1} option orders…")
        rows = ev.run(router, examples, ts, shuffles=a.shuffle)
        summaries.append(ev.summarize(router.name, rows))
        all_rows[router.name] = ev.rows_as_dicts(rows)
    md = ev.report_markdown(summaries, a.data)
    print("\n" + md)
    if a.output:
        Path(a.output).write_text(md)
        Path(a.output).with_suffix(".json").write_text(json.dumps({"summaries": summaries, "rows": all_rows}, indent=1, ensure_ascii=False))
        print(f"report: {a.output} (+ .json with every answer)")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="simpang", description="Turn your MCP tools into a small, measured router.")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="preflight check of a planned job against a model profile")
    c.add_argument("profile")
    c.add_argument("--precision")
    c.add_argument("--vram", dest="vram_gib", type=float)
    c.add_argument("--options", type=int)
    c.add_argument("--context", dest="context_tokens", type=int)
    c.add_argument("--server")
    c.add_argument("--method")
    c.add_argument("--variant")
    c.set_defaults(func=cmd_check)

    t = sub.add_parser("tools", help="list tools from an MCP server URL or a YAML/JSON file (never calls them)")
    t.add_argument("source")
    t.add_argument("--server", help="label for these tools, e.g. github")
    t.add_argument("-o", "--output", help="save as tools.yaml")
    t.set_defaults(func=cmd_tools)

    d = sub.add_parser("dataset", help="validate, split or export a routing dataset")
    d.add_argument("action", choices=["validate", "split", "export"])
    d.add_argument("data")
    d.add_argument("--tools", required=True, help="tools.yaml or MCP URL")
    d.add_argument("-o", "--output")
    d.add_argument("--split", choices=["train", "validation", "test"], help="export only this split")
    d.add_argument("--test", type=float, default=0.2)
    d.add_argument("--validation", type=float, default=0.1)
    d.set_defaults(func=cmd_dataset)

    e = sub.add_parser("eval", help="evaluate routers on a labelled dataset")
    e.add_argument("data")
    e.add_argument("--tools", required=True)
    e.add_argument("--router", action="append", required=True,
                   help="keyword | laya[:multilingual] | claude[:model-id]; repeat to compare")
    e.add_argument("--split", choices=["train", "validation", "test"])
    e.add_argument("--shuffle", type=int, default=0, help="extra runs with shuffled option order")
    e.add_argument("--limit", type=int, help="evaluate only the first N examples (smoke test)")
    e.add_argument("-o", "--output", help="write the report (markdown) and a .json with every answer")
    e.set_defaults(func=cmd_eval)

    a = p.parse_args(argv)
    if a.cmd == "dataset" and a.action == "export" and not a.output:
        p.error("dataset export needs -o")
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())



