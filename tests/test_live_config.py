"""Offline regression tests for API and pilot-run failures."""
import json
from types import SimpleNamespace as NS

import pytest

from rsql.llm.client import ChatClient, ChatResult
from rsql.llm.judge import OpenAIJudge
from rsql.linking.link import link_record
from scripts._common import base_parser, records_for


def test_pilot_filter_requires_matching_limit(monkeypatch, tmp_path):
    rows = [NS(qid=i, db_id="db") for i in range(3)]
    monkeypatch.setattr("rsql.data.bird.load_questions", lambda *_: rows)
    path = tmp_path / "pilot.jsonl"
    path.write_text("\n".join(json.dumps(dict(qid=i, db_id="db", verdicts=[False, bool(i)],
                                           keep=bool(i))) for i in range(2)))
    parser = base_parser("")
    args = parser.parse_args(["--split", "train", "--train-filter", str(path), "--limit", "2"])
    assert records_for(args, {}) == rows[1:2]
    for limit in (None, 1, 3):
        args.limit = limit
        with pytest.raises(SystemExit):
            records_for(args, {})


@pytest.mark.parametrize("endpoint", ["api.deepseek.com", "example.invalid"])
def test_flash_budget(monkeypatch, endpoint):
    monkeypatch.setenv("OPENAI_API_MODEL", "deepseek-flash")
    monkeypatch.setenv("OPENAI_API_BASE", "https://" + endpoint)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    client = ChatClient({"llm": {"retries": 1}})
    requests = []

    def post(url, **kwargs):
        requests.append(kwargs["json"])
        return NS(status_code=200, json=lambda: {"choices": [
            {"message": {"content": "1.5"}, "finish_reason": "stop"}]})

    monkeypatch.setattr(client.session, "post", post)
    assert OpenAIJudge(client).score_raw("q", "", "a", "b") == 1.5
    expected = {"type": "disabled"} if endpoint == "api.deepseek.com" else None
    assert requests[0].get("thinking") == expected


@pytest.mark.parametrize("content,reason", [(None, "length"), ("1", "length"), ("invalid", "stop")])
def test_invalid_judge_is_not_zero(content, reason):
    reply = ChatResult(content=content, extra={"finish_reason": reason})
    judge = OpenAIJudge(NS(chat=lambda **kwargs: reply))
    with pytest.raises(RuntimeError, match="judge failed"):
        judge.score_raw("q", "", "a", "b")


@pytest.mark.parametrize("mode", ["llm", "union"])
def test_failed_link_does_not_cache_fallback(cfg, first_record, db_entry, mode):
    from rsql.linking.cache import LinkStore

    client = NS(available=lambda: True, model="dummy", chat=lambda **kw: ChatResult(error="HTTP 500"))
    store = LinkStore(cfg, "dev", mode, tag="failure")
    with pytest.raises(RuntimeError, match="linking failed"):
        link_record(first_record, db_entry, cfg, client=client, store=store, mode=mode)
    assert len(store) == 0
