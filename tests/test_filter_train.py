import json
import sys
from types import SimpleNamespace

import pytest

from scripts import filter_train
from rsql.data import schema_build


@pytest.mark.parametrize("second_model", ["same", "other"])
def test_reviews_use_separate_endpoints(monkeypatch, tmp_path, second_model):
    for index, model in enumerate(("same", second_model), 1):
        prefix = f"FILTER_{index}_API_"
        monkeypatch.setenv(prefix + "BASE", f"https://review{index}.invalid/v1")
        monkeypatch.setenv(prefix + "KEY", f"dummy{index}")
        monkeypatch.setenv(prefix + "MODEL", model)

    calls = []

    def post(self, url, headers, json, timeout):
        assert json["max_tokens"] == 2048
        calls.append((url, headers["Authorization"], json["model"]))
        content = '{"correct": false}' if len(calls) == 1 else '{"correct": true}'
        return SimpleNamespace(status_code=200, json=lambda: {
            "choices": [{"message": {"content": content}}]})

    monkeypatch.setattr("requests.Session.post", post)
    record = SimpleNamespace(qid=1, db_id="db", question="q", hint="", gold_sql="SELECT 1")
    monkeypatch.setattr(filter_train, "records_for", lambda *_: [record])
    monkeypatch.setattr(schema_build, "load_schema_artifact",
                        lambda *_: {"databases": [{"db_id": "db", "tables": []}]})
    out = tmp_path / "reviews.jsonl"
    monkeypatch.setattr(sys, "argv", ["filter_train.py", "--limit", "1", "--out", str(out)])
    assert filter_train.main() == 0
    assert calls == [
        ("https://review1.invalid/v1/chat/completions", "Bearer dummy1", "same"),
        ("https://review2.invalid/v1/chat/completions", "Bearer dummy2", second_model),
    ]
    assert json.loads(out.read_text())["keep"] is True


def test_missing_second_key_does_not_use_global_key(monkeypatch):
    for name in ("BASE", "KEY", "MODEL"):
        monkeypatch.setenv("FILTER_1_API_" + name, "dummy")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.delenv("FILTER_2_API_KEY", raising=False)
    with pytest.raises(ValueError, match="FILTER_2_API_KEY"):
        filter_train.build_reviewers({})


@pytest.mark.parametrize("failed", [1, 2])
@pytest.mark.parametrize("reason", ["truncated", "invalid_json", "request_failed"])
def test_failed_review_skips_only_one_row(monkeypatch, tmp_path, failed, reason, capsys):
    from scripts._common import filtered_train
    from rsql.llm.client import ChatResult

    monkeypatch.setattr(filter_train.time, "sleep", lambda _: None)
    calls = []

    def make_client(index):
        def chat(prompt, **kwargs):
            calls.append(index)
            if index == failed and "bad question" in prompt:
                if reason == "truncated":
                    return ChatResult(content='{"correct": true}', extra={"finish_reason": "length"})
                if reason == "request_failed":
                    return ChatResult(error="HTTP 503")
                return ChatResult(content="invalid")
            return ChatResult(content='{"correct": true}')
        return SimpleNamespace(chat=chat)

    monkeypatch.setattr(filter_train, "build_reviewers", lambda cfg: [make_client(1), make_client(2)])
    rows = [SimpleNamespace(qid=i, db_id="db", question=q, hint="", gold_sql="SELECT 1")
            for i, q in enumerate(["bad question", "good question"])]
    monkeypatch.setattr(filter_train, "records_for", lambda *_: rows)
    monkeypatch.setattr(schema_build, "load_schema_artifact",
                        lambda *_: {"databases": [{"db_id": "db", "tables": []}]})
    out = tmp_path / "reviews.jsonl"
    argv = ["filter_train.py", "--limit", "2", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    assert filter_train.main() == 0
    assert "kept 1, dropped 0, skipped 1" in capsys.readouterr().out
    original = out.read_bytes()
    skipped, good = map(json.loads, out.read_text().splitlines())
    assert skipped["status"] == "skipped" and skipped["reason"] == reason
    assert skipped["failed_reviewer"] == failed and skipped["keep"] is False
    assert skipped["verdicts"] == [True] * (failed - 1)
    assert good["qid"] == 1 and good["keep"]
    assert filtered_train(rows, out) == rows[1:]
    argv.extend(["--resume", "--max-calls", "0"])
    assert filter_train.main() == 0
    assert out.read_bytes() == original
    assert calls == [1] * (failed - 1) + [failed] * 3 + [1, 2]


def test_resume_retries_only_truncated_reviewer(monkeypatch, tmp_path):
    from rsql.llm.client import ChatResult

    calls = []

    def first(**kwargs):
        calls.append((1, kwargs["max_tokens"]))
        return ChatResult(content='{"correct": false}')

    def second(**kwargs):
        calls.append((2, kwargs["max_tokens"]))
        if kwargs["max_tokens"] < 8192:
            return ChatResult(content='{"correct": false}', extra={"finish_reason": "length"})
        return ChatResult(content='{"correct": true}')

    clients = [SimpleNamespace(chat=first), SimpleNamespace(chat=second)]
    monkeypatch.setattr(filter_train, "build_reviewers", lambda cfg: clients)
    rows = [SimpleNamespace(qid=q, db_id="db", question="q", hint="", gold_sql="SELECT 1")
            for q in (10, 11)]
    monkeypatch.setattr(filter_train, "records_for", lambda *_: rows)
    monkeypatch.setattr(schema_build, "load_schema_artifact",
                        lambda *_: {"databases": [{"db_id": "db", "tables": []}]})
    out = tmp_path / "reviews.jsonl"
    out.write_text(json.dumps(dict(qid=10, db_id="db", verdicts=[False, False], keep=False)) + "\n")
    prefix = out.read_bytes()
    argv = ["filter_train.py", "--resume", "--limit", "2", "--out", str(out), "--max-calls", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        filter_train.main()
    assert not calls and out.read_bytes() == prefix
    argv[-1] = "2"
    assert filter_train.main() == 0
    assert out.read_bytes().startswith(prefix)
    data = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["qid"] for r in data] == [10, 11]
    assert data[1]["keep"] and data[1]["verdicts"] == [False, True]
    argv[-1] = "0"
    assert filter_train.main() == 0
    assert calls == [(1, 2048), (2, 2048), (2, 4096), (2, 8192)]


@pytest.mark.parametrize("bad", ["wrong_id", "inconsistent", "duplicate", "partial", "no_newline"])
def test_resume_rejects_bad_prefix(bad):
    from io import StringIO

    row = dict(qid=0, db_id="db", verdicts=[True, False], keep=True)
    if bad == "wrong_id":
        row["qid"] = 1
    if bad == "inconsistent":
        row["keep"] = False
    line = json.dumps(row) + "\n"
    text = {"duplicate": line * 2, "partial": line + "{", "no_newline": line.strip()}.get(bad, line)
    with pytest.raises(ValueError):
        filter_train.resume_position(StringIO(text), [SimpleNamespace(qid=i, db_id="db") for i in (0, 1)])
