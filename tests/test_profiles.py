from pathlib import Path

import pytest

from simpang.profile import _compile, check, load_profile

PROFILES = sorted((Path(__file__).parent.parent / "profiles").glob("*.yaml"))


@pytest.mark.parametrize("path", PROFILES, ids=lambda p: p.stem)
def test_every_profile_loads_and_every_rule_has_a_source(path):
    profile = load_profile(path)
    assert profile.rules and all(r.source for r in profile.rules)


def test_nemotron_blocks_nvfp4_and_small_gpu():
    p = load_profile(PROFILES[[x.stem for x in PROFILES].index("nemotron-3.5-decision-8b")])
    levels = [f.level for f in check(p, precision="nvfp4", vram_gib=16)]
    assert levels.count("block") == 2
    assert not [f for f in check(p, precision="bf16", vram_gib=24) if f.level == "block"]


def test_transformers_option_limit():
    p = load_profile(PROFILES[[x.stem for x in PROFILES].index("nemotron-3.5-decision-8b")])
    assert any(f.level == "block" for f in check(p, server="transformers", options=40))
    assert not any(f.level == "block" for f in check(p, server="vllm", options=40))


@pytest.mark.parametrize("expr", ["__import__('os')", "open('x')", "vram_gib.real", "foo > 1"])
def test_rules_cannot_run_code(expr):
    with pytest.raises(ValueError):
        _compile(expr)
