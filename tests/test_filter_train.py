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


def test_truncated_first_review_leaves_output_available(monkeypatch, tmp_path):
    from rsql.llm.client import ChatResult

    def incomplete(**kwargs):
        return ChatResult(content='{"correct": true}', extra={"finish_reason": "length"})

    reviewer = SimpleNamespace(chat=incomplete)
    monkeypatch.setattr(filter_train, "build_reviewers", lambda cfg: [reviewer, reviewer])
    record = SimpleNamespace(qid=1, db_id="db", question="q", hint="", gold_sql="SELECT 1")
    monkeypatch.setattr(filter_train, "records_for", lambda *_: [record])
    monkeypatch.setattr(schema_build, "load_schema_artifact",
                        lambda *_: {"databases": [{"db_id": "db", "tables": []}]})
    out = tmp_path / "reviews.jsonl"
    monkeypatch.setattr(sys, "argv", ["filter_train.py", "--limit", "1", "--out", str(out)])
    with pytest.raises(SystemExit):
        filter_train.main()
    assert not out.exists()
