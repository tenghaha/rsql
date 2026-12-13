"""GRPO trainer -- a direct implementation of the paper's Algorithm 1.

Per training step, for one question:

1. sample ``G`` completions from the current policy (``pi_theta``);
2. score each with the composite reward (exec, judge, syntax, schema, ngram, format);
3. ``A_i = r_i - mean(r)``  (the paper centres, it does not divide by the standard deviation);
4. one policy update on ``min(ratio*A, clip(ratio)*A) - beta*KL(pi_theta || pi_ref)``.

Two implementation choices are worth knowing about:

* **Per-completion backward.** Completions are pushed through the model one at a time and
  their gradients accumulate. This makes peak memory independent of ``G``, which is the only
  way ``G=6`` fits next to a 4-bit 3B model on a 5 GB budget. When ``num_iterations == 1``
  the ratio is 1 by construction, so the detached log-probability of the same forward *is*
  ``log pi_old`` -- no extra forward pass is needed (``grpo.reuse_old_logps``).
* **Reference policy = the same weights with the LoRA adapter disabled.** No second model in
  memory.
"""

from __future__ import annotations

import json
import math
import os
import random
import time

import torch

from ..llm.client import ChatClient
from ..llm.judge import build_judge
from ..logging_utils import JsonlWriter, log as _log, write_run_meta
from ..rewards.composite import RewardEvaluator, advantages, check_weight_invariant, context_for_record
from . import modeling
from .dataset import TrainingExample
from .loss import completion_logprobs, grpo_terms
from .rollout import sample_group

__all__ = ["GRPOTrainer"]


class GRPOTrainer:
    def __init__(self, cfg: dict, examples: list[TrainingExample], out_dir: str,
                 judge=None, evaluator: RewardEvaluator | None = None):
        self.cfg = cfg
        self.examples = list(examples)
        self.out_dir = out_dir
        self.grp_cfg = cfg.get("grpo") or {}
        self.model_cfg = cfg.get("model") or {}
        self.log_every = int(self.grp_cfg.get("log_every", 1))
        self.group_size = int(self.grp_cfg.get("group_size", 6))
        self.judge = judge
        self.evaluator = evaluator or RewardEvaluator(cfg, judge=judge)
        self.metrics = JsonlWriter(os.path.join(out_dir, "train_metrics.jsonl"))
        self.samples = JsonlWriter(os.path.join(out_dir, "completions.jsonl"))
        self.model = None
        self.tokenizer = None
        self.optimizer = None
        self.scheduler = None
        self.global_step = 0
        self.stats = {"steps": 0, "examples_seen": 0, "zero_advantage_steps": 0,
                      "truncated_completions": 0, "empty_completions": 0}

    # -- setup ---------------------------------------------------------------
    def setup(self, log=_log) -> None:
        os.makedirs(self.out_dir, exist_ok=True)
        self.tokenizer = modeling.load_tokenizer(self.model_cfg["path"])
        self.model = modeling.load_model(self.cfg, for_training=True)
        self.model = modeling.apply_lora(self.model, self.cfg)
        self.model.train()
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        log(f"[grpo] trainable params: {modeling.trainable_parameter_counts(self.model)}")
        if torch.cuda.is_available():
            log(f"[grpo] vram: {modeling.vram_report()}")

    def _build_optimizer(self):
        params = [p for p in self.model.parameters() if p.requires_grad]
        lr = float(self.grp_cfg.get("learning_rate", 1e-6))
        weight_decay = float(self.grp_cfg.get("weight_decay", 0.0))
        return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.99), weight_decay=weight_decay)

    def _total_steps(self) -> int:
        epochs = int(self.grp_cfg.get("epochs", 3))
        accum = max(1, int(self.grp_cfg.get("grad_accum", 1)))
        return max(1, math.ceil(len(self.examples) * epochs / accum))

    def _build_scheduler(self):
        from transformers import get_constant_schedule_with_warmup

        warmup_ratio = float(self.grp_cfg.get("warmup_ratio", 0.001))
        warmup_steps = max(1, int(round(self._total_steps() * warmup_ratio)))
        return get_constant_schedule_with_warmup(self.optimizer, num_warmup_steps=warmup_steps)

    # -- one update ----------------------------------------------------------
    def _completion_loss(self, example: TrainingExample, rollouts, advantages_list) -> dict:
        cfg = self.grp_cfg
        epsilon = float(cfg.get("epsilon", 0.2))
        beta = float(cfg.get("beta", 0.04))
        device = modeling.device_of(self.model)
        loss_norm = str(cfg.get("loss_norm", "group_tokens"))
        reuse_old = bool(cfg.get("reuse_old_logps", True))
        chunk = int(cfg.get("logits_chunk", 256))
        grad_ckpt = bool(cfg.get("gradient_checkpointing", True))

        active = [r for r, adv in zip(rollouts, advantages_list) if r.n_tokens > 0]
        active_adv = [adv for r, adv in zip(rollouts, advantages_list) if r.n_tokens > 0]
        if not active:
            return {"loss": 0.0, "tokens": 0}
        group_tokens = sum(r.n_tokens for r in active)
        mean_tokens = group_tokens / len(active)

        total_loss = 0.0
        n_done = 0
        started = time.perf_counter()
        for rollout, advantage in zip(active, active_adv):
            ids = torch.tensor([rollout.input_ids], dtype=torch.long, device=device)
            attn = torch.ones_like(ids)
            mask = torch.tensor([rollout.mask], dtype=torch.float32, device=device)
            prompt_len = len(rollout.prompt_ids)

            logp = completion_logprobs(self.model, ids, attn, prompt_len, chunk=chunk,
                                       use_checkpoint=grad_ckpt)
            if reuse_old:
                old_logp = logp.detach()
            else:
                with torch.no_grad():
                    old_logp = completion_logprobs(self.model, ids, attn, prompt_len,
                                                   chunk=chunk, use_checkpoint=False).detach()
            ref_logp = None
            if beta > 0:
                with torch.no_grad(), modeling.adapter_disabled(self.model):
                    ref_logp = completion_logprobs(self.model, ids, attn, prompt_len,
                                                   chunk=chunk, use_checkpoint=False).detach()

            terms = grpo_terms(logp, old_logp, ref_logp, advantage, mask,
                               epsilon=epsilon, beta=beta)
            scale = 1.0 / group_tokens if loss_norm == "group_tokens" else 1.0 / (len(active) * mean_tokens)
            loss = -(terms["surrogate_sum"]) * scale
            if terms["kl_sum"] is not None:
                loss = loss + beta * terms["kl_sum"] * scale
            loss.backward()
            total_loss += float(loss.detach())
            n_done += 1

        return {"loss": total_loss, "tokens": group_tokens, "seconds": time.perf_counter() - started,
                "completions": n_done}

    def train(self, max_steps: int | None = None, log=_log) -> dict:
        if self.model is None:
            self.setup(log=log)
        write_run_meta(self.out_dir, self.cfg, {
            "trainer": "grpo",
            "n_examples": len(self.examples),
            "group_size": self.group_size,
        })
        ok, evidence = check_weight_invariant(self.cfg)
        if not ok:
            log(f"[grpo] WARNING reward weight invariant violated: {evidence}")

        seed = int((self.cfg.get("run") or {}).get("seed", 42))
        random.seed(seed)
        torch.manual_seed(seed)
        epochs = int(self.grp_cfg.get("epochs", 1))
        max_steps = int(max_steps) if max_steps else None
        max_new = int(self.grp_cfg.get("max_new_tokens", 256))
        temperature = float(self.grp_cfg.get("temperature", 1.0))
        top_p = float(self.grp_cfg.get("top_p", 1.0))
        max_prompt = int(self.model_cfg.get("max_prompt_tokens", 1400))
        save_steps = int(self.grp_cfg.get("save_steps", 0))
        grad_clip = float(self.grp_cfg.get("max_grad_norm", 1.0))
        start = time.perf_counter()

        for epoch in range(epochs):
            order = list(range(len(self.examples)))
            random.Random(seed + epoch).shuffle(order)
            for index in order:
                example = self.examples[index]
                prompt_text = modeling.build_prompt_text(self.tokenizer, example.prompt_text)
                ids = modeling.prompt_ids(self.tokenizer, prompt_text, max_tokens=max_prompt)
                # Rollouts must be sampled with dropout disabled: with the model in train()
                # mode the LoRA dropout path is active and the 3B model degenerates into
                # token salad (verified on this host). evaluate -> train is the standard
                # sequence, and it also keeps the value of pi_old well defined.
                self.model.eval()
                rollouts = sample_group(
                    self.model, self.tokenizer, ids, group_size=self.group_size,
                    max_new_tokens=max_new, temperature=temperature, top_p=top_p,
                )
                self.model.train()
                self.stats["truncated_completions"] += sum(1 for r in rollouts if r.truncated)
                self.stats["empty_completions"] += sum(1 for r in rollouts if r.n_tokens == 0)

                context = context_for_record(example.record, self.cfg, judge=self.judge)
                breakdowns = self.evaluator.evaluate_group(context, [r.text for r in rollouts])
                rewards = [b.total for b in breakdowns]
                adv = advantages(rewards, scale=str(self.grp_cfg.get("advantage_scale", "mean")))
                if max(abs(value) for value in adv) < 1e-9:
                    self.stats["zero_advantage_steps"] += 1

                self.optimizer.zero_grad(set_to_none=True)
                result = self._completion_loss(example, rollouts, adv)
                if result["tokens"] == 0:
                    continue
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad], grad_clip)
                self.optimizer.step()
                self.scheduler.step()

                self.global_step += 1
                self.stats["steps"] += 1
                self.stats["examples_seen"] += 1
                self._log_step(epoch, example, rewards, adv, breakdowns, rollouts, result, log)

                if save_steps and self.global_step % save_steps == 0:
                    self.save(f"checkpoint-{self.global_step}", log=log)
                if max_steps and self.global_step >= max_steps:
                    self.metrics.close()
                    self.stats["seconds"] = round(time.perf_counter() - start, 1)
                    return self.stats
        self.metrics.close()
        self.stats["seconds"] = round(time.perf_counter() - start, 1)
        return self.stats

    def _log_step(self, epoch, example, rewards, adv, breakdowns, rollouts, result, log) -> None:
        component = {
            name: round(sum(b.rewards[name] for b in breakdowns) / max(1, len(breakdowns)), 4)
            for name in ("exec", "judge", "syntax", "schema", "ngram", "format")
        }
        record = {
            "step": self.global_step,
            "epoch": epoch,
            "qid": example.qid,
            "db_id": getattr(example.record, "db_id", ""),
            "loss": round(result.get("loss", 0.0), 6),
            "rewards": [round(r, 4) for r in rewards],
            "advantage_mean": round(sum(adv) / max(1, len(adv)), 6),
            "advantage_absmax": round(max((abs(a) for a in adv), default=0.0), 6),
            "component_means": component,
            "exec_rate": round(component["exec"], 4),
            "mean_completion_tokens": round(
                sum(r.n_tokens for r in rollouts) / max(1, len(rollouts)), 1),
            "truncated": sum(1 for r in rollouts if r.truncated),
            "lr": self.scheduler.get_last_lr()[0] if self.scheduler else None,
            "seconds": round(result.get("seconds", 0.0), 2),
            "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else None,
        }
        self.metrics.write(record)
        # keep the raw completions: the paper's A.2/A.6 analyses are exactly this table
        self.samples.write({
            "step": self.global_step,
            "qid": example.qid,
            "completions": [
                {"reward": round(reward, 4), "rewards": breakdown.rewards,
                 "n_tokens": rollout.n_tokens, "truncated": rollout.truncated,
                 "text": rollout.text[:2000]}
                for rollout, reward, breakdown in zip(rollouts, rewards, breakdowns)
            ],
        })
        if self.global_step % self.log_every == 0:
            log(
                f"[grpo] step {self.global_step} qid={record['qid']} loss={record['loss']:.4f} "
                f"R={record['rewards']} exec={component['exec']:.2f} "
                f"toks={record['mean_completion_tokens']} lr={record['lr']:.2e}"
            )

    # -- persistence ---------------------------------------------------------
    def save(self, tag: str = "final", log=_log) -> str:
        path = os.path.join(self.out_dir, tag)
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        with open(os.path.join(path, "trainer_state.json"), "w", encoding="utf-8") as fh:
            json.dump({"global_step": self.global_step, "stats": self.stats}, fh, indent=2)
        self.metrics.close()
        self.samples.close()
        log(f"[grpo] saved {path}")
        return path


def build_judge_for(cfg: dict, run_dir: str, client: ChatClient | None = None):
    cache = None
    if ((cfg.get("rewards") or {}).get("judge") or {}).get("cache", True):
        cache = os.path.join(run_dir, "judge_cache.jsonl")
    return build_judge(cfg, cache_path=cache, client=client)
