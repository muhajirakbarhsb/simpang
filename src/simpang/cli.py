"""simpang CLI. `simpang check <profile> [--precision ..] [--vram ..] ...` runs the preflight check."""

from __future__ import annotations

import argparse
import sys

from simpang.profile import check, load_profile


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="simpang")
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
    a = p.parse_args(argv)

    profile = load_profile(a.profile)
    job = {k: v for k, v in vars(a).items() if k not in ("cmd", "profile") and v is not None}
    findings = check(profile, **job)
    for f in findings:
        tag = "" if f.verified else " (unverified)"
        print(f"[{f.level.upper():7}] {f.message}{tag}\n          {f.source}")
    blocked = any(f.level == "block" for f in findings)
    print(f"\n{profile.name}: {'BLOCKED' if blocked else 'OK'} ({len(findings)} findings)")
    return 1 if blocked else 0


if __name__ == "__main__":
    sys.exit(main())
