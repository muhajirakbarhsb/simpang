import json
from pathlib import Path

import httpx
import pytest

from simpang import dataset, tools
from simpang.cli import main

EX = Path(__file__).parent.parent / "examples" / "assistant"


def toolset():
    return tools.from_file(EX / "tools.yaml")


def test_example_tools_load_and_clean():
    ts = toolset()
    assert len(ts.tools) == 8 and "email_send" in ts.names()


def test_tool_text_is_cleaned_and_capped(tmp_path):
    f = tmp_path / "t.yaml"
    f.write_text(json.dumps({"tools": [{"name": "x", "description": "a\x00b" + "y" * 5000}]}))
    t = tools.from_file(f).tools[0]
    assert "\x00" not in t.description and len(t.description) == tools.MAX_DESCRIPTION_CHARS


def test_bad_or_duplicate_tool_names_rejected(tmp_path):
    f = tmp_path / "t.yaml"
    f.write_text(json.dumps({"tools": [{"name": "rm -rf /"}]}))
    with pytest.raises(ValueError):
        tools.from_file(f)
    f.write_text(json.dumps({"tools": [{"name": "a"}, {"name": "a"}]}))
    with pytest.raises(ValueError, match="duplicate"):
        tools.from_file(f)


def test_reserved_option_names_clash(tmp_path):
    f = tmp_path / "t.yaml"
    f.write_text(json.dumps({"tools": [{"name": "none"}]}))
    with pytest.raises(ValueError, match="reserved"):
        dataset.options(tools.from_file(f))


def test_from_mcp_lists_tools_with_pagination_and_never_calls_them():
    methods = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        methods.append(body["method"])
        if body["method"] == "initialize":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {}},
                                  headers={"mcp-session-id": "s1"})
        if body["method"] == "notifications/initialized":
            return httpx.Response(202)
        assert req.headers["mcp-session-id"] == "s1"
        if not body["params"].get("cursor"):
            sse = 'event: message\ndata: {"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"a"}],"nextCursor":"p2"}}\n\n'
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 3, "result": {"tools": [{"name": "b"}]}})

    ts = tools.from_mcp("https://mcp.example/mcp", server="demo", transport=httpx.MockTransport(handler))
    assert ts.names() == ["demo/a", "demo/b"]
    assert "tools/call" not in methods


def test_sample_dataset_is_valid_and_covers_special_options():
    ex = dataset.load(EX / "sample.jsonl")
    problems = dataset.validate(ex, toolset())
    assert not [p for p in problems if p.level == "error"]
    assert {dataset.NO_TOOL, dataset.CLARIFY} <= {e.label for e in ex}


def test_validate_catches_unknown_label_and_unreviewed_test_label():
    ex = [dataset.Example(state="halo", label="nope", label_source="human"),
          dataset.Example(state="x", label="none", label_source="synthetic_reviewed", split="test")]
    msgs = [p.message for p in dataset.validate(ex, toolset())]
    assert any("not an option" in m for m in msgs)
    assert any("test examples need" in m for m in msgs)


def test_split_is_stratified_and_keeps_existing_test():
    ex = [dataset.Example(state=f"q{i}", label="none", label_source="human") for i in range(10)]
    ex[0].split = "test"
    out = dataset.split(ex, test=0.2, validation=0.1)
    assert out[0].split == "test"
    assert sum(e.split == "test" for e in out) == 1 + round(9 * 0.2)


def test_system_one_export_has_tools_plus_special_options(tmp_path):
    ex = dataset.load(EX / "sample.jsonl")
    out = tmp_path / "s1.jsonl"
    assert dataset.export_system_one(ex, toolset(), out) == len(ex)
    rec = json.loads(out.read_text().splitlines()[0])
    crit = rec["questions"][0]["criteria"]
    assert rec["questions"][0]["type"] == "choice" and list(crit)[-2:] == ["none", "clarify"]
    assert rec["answers"] == ["calendar_create_event"]


def test_cli_validate(capsys):
    assert main(["dataset", "validate", str(EX / "sample.jsonl"), "--tools", str(EX / "tools.yaml")]) == 0
    assert "16 examples" in capsys.readouterr().out
