from pathlib import Path

import pytest
import yaml

from simpang.profile import Profile, _compile, check, load_profile

DIR = Path(__file__).parent.parent / "profiles"
PROFILES = sorted(DIR.glob("*.yaml"))


def prof(name):
    return load_profile(DIR / f"{name}.yaml")


@pytest.mark.parametrize("path", PROFILES, ids=lambda p: p.stem)
def test_every_profile_loads_with_sourced_rules(path):
    p = load_profile(path)
    assert p.rules and all(r.source for r in p.rules)
    assert all(v.params_b <= 10 for v in p.variants)


def test_large_variants_are_refused():
    data = yaml.safe_load((DIR / "kev.yaml").read_text())
    data["variants"].append({"name": "27b", "params_b": 27})
    with pytest.raises(ValueError, match="small decision models only"):
        Profile.model_validate(data)


def test_unverified_rule_cannot_block():
    data = yaml.safe_load((DIR / "kev.yaml").read_text())
    data["rules"][0] |= {"level": "block", "verified": False}
    with pytest.raises(ValueError, match="unverified"):
        Profile.model_validate(data)


def test_nemotron_blocks_quantized_and_small_gpu():
    p = prof("nemotron-3.5-decision-8b")
    blocks = [f for f in check(p, precision="nvfp4", method="lora", vram_gib=12) if f.level == "block"]
    assert len(blocks) == 3
    assert not [f for f in check(p, precision="bf16", method="lora", vram_gib=24) if f.level == "block"]


def test_nemotron_option_limit_is_only_a_warning():
    found = check(prof("nemotron-3.5-decision-8b"), server="transformers", options=40)
    assert [f.level for f in found if not f.verified] == ["warn"]


def test_laya_has_no_lora_and_prefers_multilingual():
    p = prof("laya")
    assert any(f.level == "block" for f in check(p, method="lora"))
    assert any(f.level == "warn" for f in check(p, variant="english"))


def test_kev_must_start_from_released_checkpoint():
    assert any(f.level == "block" for f in check(prof("kev"), method="from_base"))


def test_clef_flash_is_eval_only():
    p = prof("clef-flash")
    assert p.status == "eval_only"
    assert any(f.level == "block" for f in check(p, method="lora"))


@pytest.mark.parametrize("expr", ["__import__('os')", "open('x')", "vram_gib.real", "foo > 1"])
def test_rules_cannot_run_code(expr):
    with pytest.raises(ValueError):
        _compile(expr)
