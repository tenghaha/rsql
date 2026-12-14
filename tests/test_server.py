import json
from types import SimpleNamespace as NS

import pytest

from scripts._common import base_parser, filtered_train, load, run_limit
from rsql.linking.link import link_record
from rsql.linking.cache import LinkStore
from rsql.inference.pipeline import run_inference


def test_gpu_and_limits(monkeypatch):
    import os
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "")
    args = base_parser("").parse_args(["--gpu", "2", "--config", "configs/grpo_3b_full.yaml"])
    cfg = load(args)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2"
    assert run_limit(args, cfg) is None
    assert cfg["run"]["effective_limit"] is None


@pytest.mark.parametrize("options,expected", [
    (["--dry-run"], 5),
    (["--dry-run", "--config", "configs/grpo_3b_smoke.yaml"], 4),
    (["--limit", "3"], 3),
    (["--dry-run", "--limit", "7"], 7),
    (["--limit", "300"], 300),
])
def test_run_scope(options, expected):
    args = base_parser("").parse_args(options)
    cfg = load(args)
    assert run_limit(args, cfg) == cfg["run"]["effective_limit"] == expected


@pytest.mark.parametrize("options", [["--limit", "0"], ["--limit", "-1"],
                                      ["--dry-run", "--limit", "201"]])
def test_invalid_scope(options):
    with pytest.raises(SystemExit):
        load(base_parser("").parse_args(options))


def test_union_cache_isolation(cfg, first_record, db_entry):
    store = LinkStore(cfg, "dev", "heuristic", tag="legacy")
    store.put(first_record.qid, {"mode": "union", "tables": ["leak"]})
    payload = link_record(first_record, db_entry, cfg, store=store, mode="heuristic")
    assert payload["mode"] == "heuristic"
    assert "leak" not in payload["tables"]


@pytest.mark.parametrize("mode", ["gold", "union", "none", "llm_union_gold"])
def test_no_gold_in_inference(mode, tmp_path):
    with pytest.raises(ValueError, match="linking"):
        run_inference({"linking": {"mode": mode}}, [], str(tmp_path))


def test_filter(tmp_path):
    path = tmp_path / "filter.jsonl"
    row = dict(qid=1, db_id="db", keep=True, verdicts=[False, True])
    path.write_text(json.dumps(row))
    records = [NS(qid=1, db_id="db")]
    assert filtered_train(records, path) == records
    with pytest.raises(ValueError):
        filtered_train(records + [NS(qid=2, db_id="db")], path)


def test_accumulation_and_checkpoint(monkeypatch, tmp_path):
    import torch
    from rsql.training import grpo
    cfg = {"grpo": {"epochs": 1, "grad_accum": 2, "save_steps": 1}}
    example = NS(qid=1, prompt_text="", record=NS())
    trainer = grpo.GRPOTrainer(cfg, [example] * 3, str(tmp_path), evaluator=NS(
        evaluate_group=lambda *_: [NS(total=1, rewards=dict.fromkeys(
            ["exec", "judge", "syntax", "schema", "ngram", "format"], 1))]))
    model = trainer.model = torch.nn.Linear(1, 1, bias=False)
    trainer.tokenizer = NS(save_pretrained=lambda *_: None)
    model.save_pretrained = lambda *_: None
    trainer.optimizer = torch.optim.SGD(model.parameters(), lr=1)
    trainer.scheduler = torch.optim.lr_scheduler.LambdaLR(trainer.optimizer, lambda _: 1)
    monkeypatch.setattr(grpo.modeling, "build_prompt_text", lambda *_: "")
    monkeypatch.setattr(grpo.modeling, "prompt_ids", lambda *a, **k: [1])
    monkeypatch.setattr(grpo, "sample_group", lambda *a, **k: [NS(text="", n_tokens=1, truncated=False)])
    monkeypatch.setattr(grpo, "context_for_record", lambda *a, **k: None)

    def backward(*args):
        (model.weight.sum() * 0.25).backward()
        return {"tokens": 1}

    monkeypatch.setattr(trainer, "_completion_loss", backward)
    before = model.weight.item()
    assert trainer.train()["steps"] == 2
    assert model.weight.item() == pytest.approx(before - 0.5)
    assert len((tmp_path / "completions.jsonl").read_text().splitlines()) == 3


@pytest.mark.parametrize("norm,expected", [("completion_mean", 0), ("group_tokens", 0.5)])
def test_length_weighting(monkeypatch, tmp_path, norm, expected):
    import torch
    from rsql.training import grpo
    from rsql.training.rollout import Rollout
    trainer = grpo.GRPOTrainer({"grpo": {"loss_norm": norm, "beta": 0}}, [], str(tmp_path))
    trainer.model = torch.nn.Linear(1, 1)
    param = trainer.model.weight
    monkeypatch.setattr(grpo, "completion_logprobs",
                        lambda model, ids, *a, **k: param.expand(1, ids.size(1) - 1))
    candidates = [Rollout([1], [2] * n, [1] * n, "") for n in (1, 3)]
    trainer._completion_loss(None, candidates, [1, -1])
    assert param.grad.item() == pytest.approx(expected)
    trainer.metrics.close()
    trainer.samples.close()
