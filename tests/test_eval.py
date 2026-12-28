from pathlib import Path

import pytest

from simpang import dataset, tools
from simpang import eval as ev
from simpang.cli import main
from simpang.routers import get_router
from simpang.routers.base import Decision, Router

EX = Path(__file__).parent.parent / "examples" / "assistant"


class Oracle(Router):
    """Always right, with full confidence."""
    name = "oracle"

    def __init__(self, labels):
        self.labels = labels

    def decide(self, state, options):
        return Decision(choice=self.labels[state], confidence=1.0, cost_usd=0.001, latency_ms=5)


class FirstOption(Router):
    """Picks whatever comes first: maximally sensitive to option order."""
    name = "first"

    def decide(self, state, options):
        return Decision(choice=next(iter(options)))


def data():
    return dataset.load(EX / "sample.jsonl"), tools.from_file(EX / "tools.yaml")


def test_wilson_interval():
    lo, hi = ev.wilson(150, 200)
    assert lo == pytest.approx(0.686, abs=0.005) and hi == pytest.approx(0.805, abs=0.005)
    assert ev.wilson(0, 0) == (0.0, 0.0)


def test_oracle_scores_perfectly_with_sweep_and_cost():
    ex, ts = data()
    s = ev.summarize("oracle", ev.run(Oracle({e.state: e.label for e in ex}), ex, ts, shuffles=1))
    assert s["accuracy"] == 1.0 and s["no_tool"]["accuracy"] == 1.0 and s["order_flip_rate"] == 0.0
    assert s["threshold_sweep"][0] == {"threshold": 0.0, "coverage": 1.0, "accuracy": 1.0}
    assert s["cost_usd"]["per_1000"] == pytest.approx(1.0)


def test_order_sensitive_router_is_caught():
    ex, ts = data()
    s = ev.summarize("first", ev.run(FirstOption(), ex, ts, shuffles=3))
    assert s["order_flip_rate"] > 0.5


def test_keyword_baseline_runs_and_reports_per_language():
    ex, ts = data()
    s = ev.summarize("keyword", ev.run(get_router("keyword"), ex, ts))
    assert s["n"] == len(ex) and set(s["per_lang"]) == {"id", "en", "mixed"}
    assert "keyword" in ev.report_markdown([s], "sample")


def test_language_codes_accepted():
    assert dataset.Example(state="halo", label="none", label_source="human", lang="ms").lang == "ms"
    with pytest.raises(ValueError):
        dataset.Example(state="halo", label="none", label_source="human", lang="Bahasa!")


def test_unknown_router():
    with pytest.raises(ValueError):
        get_router("gpt")


def test_cli_eval_writes_report(tmp_path, capsys):
    out = tmp_path / "r.md"
    rc = main(["eval", str(EX / "sample.jsonl"), "--tools", str(EX / "tools.yaml"), "--router", "keyword", "-o", str(out)])
    assert rc == 0 and out.exists() and out.with_suffix(".json").exists()
