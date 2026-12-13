"""Supervised fine-tuning baseline (direct SQL prediction, appendix A.1).

Loss is computed only on the completion tokens (the prompt is masked with ``-100``) and the
LM head is applied in chunks, reusing :func:`rsql.training.loss.completion_logprobs`, so a
2048-token example does not have to materialise a 2048x151936 logits tensor.
"""

from __future__ import annotations

import json
import math
import os
import random
import time

import torch

from ..logging_utils import JsonlWriter, log as _log, write_run_meta
from . import modeling
from .loss import completion_logprobs

__all__ = ["SFTTrainer"]


class SFTTrainer:
    def __init__(self, cfg: dict, examples: list[dict], out_dir: str):
        self.cfg = cfg
        self.examples = list(examples)
        self.out_dir = out_dir
        self.sft_cfg = cfg.get("sft") or {}
        self.model_cfg = cfg.get("model") or {}
        self.metrics = JsonlWriter(os.path.join(out_dir, "train_metrics.jsonl"))
        self.model = None
        self.tokenizer = None
        self.global_step = 0
        self.stats = {"steps": 0, "examples_seen": 0}

    def setup(self, log=_log) -> None:
        os.makedirs(self.out_dir, exist_ok=True)
        self.tokenizer = modeling.load_tokenizer(self.model_cfg["path"])
        self.model = modeling.load_model(self.cfg, for_training=True)
        self.model = modeling.apply_lora(self.model, self.cfg)
        self.model.train()
        params = [p for p in self.model.parameters() if p.requires_grad]
        lr = float(self.sft_cfg.get("learning_rate", 1e-5))
        self.optimizer = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.99))
        self.scheduler = self._build_scheduler()
        log(f"[sft] trainable params: {modeling.trainable_parameter_counts(self.model)}")

    def _total_steps(self) -> int:
        accum = max(1, int(self.sft_cfg.get("grad_accum", 1)))
        return max(1, math.ceil(len(self.examples) * int(self.sft_cfg.get("epochs", 3)) / accum))

    def _build_scheduler(self):
        from transformers import get_cosine_schedule_with_warmup, get_constant_schedule_with_warmup

        warmup = round(self._total_steps() * float(self.sft_cfg.get("warmup_ratio", 0.03)))
        if str(self.sft_cfg.get("scheduler", "cosine")).lower() == "cosine":
            return get_cosine_schedule_with_warmup(self.optimizer, warmup, self._total_steps())
        return get_constant_schedule_with_warmup(self.optimizer, warmup)

    def _encode(self, prompt: str, completion: str) -> tuple[list[int], int]:
        prompt_text = modeling.build_prompt_text(self.tokenizer, prompt)
        prompt_ids = modeling.prompt_ids(
            self.tokenizer, prompt_text, max_tokens=int(self.model_cfg.get("max_prompt_tokens", 1400))
        )
        completion_ids = self.tokenizer(completion, add_special_tokens=False)["input_ids"]
        if self.tokenizer.eos_token_id is not None:
            completion_ids = completion_ids + [self.tokenizer.eos_token_id]
        max_length = int(self.sft_cfg.get("max_length", 2048))
        prompt_ids = prompt_ids[-(max_length - 16):]
        room = max_length - len(prompt_ids)
        completion_ids = completion_ids[:room]
        return prompt_ids + completion_ids, len(prompt_ids)

    def train(self, max_steps: int | None = None, log=_log) -> dict:
        if self.model is None:
            self.setup(log=log)
        write_run_meta(self.out_dir, self.cfg, {"trainer": "sft", "n_examples": len(self.examples)})
        seed = int((self.cfg.get("run") or {}).get("seed", 42))
        random.seed(seed)
        torch.manual_seed(seed)
        epochs = int(self.sft_cfg.get("epochs", 3))
        accum = max(1, int(self.sft_cfg.get("grad_accum", 1)))
        grad_clip = float(self.sft_cfg.get("max_grad_norm", 1.0))
        chunk = int(self.sft_cfg.get("logits_chunk", 256))
        device = modeling.device_of(self.model)
        max_steps = int(max_steps) if max_steps else None
        save_steps = int(self.sft_cfg.get("save_steps", 0))
        started = time.perf_counter()
        pending = 0

        self.optimizer.zero_grad(set_to_none=True)
        for epoch in range(epochs):
            order = list(range(len(self.examples)))
            random.Random(seed + epoch).shuffle(order)
            for pos, index in enumerate(order):
                item = self.examples[index]
                ids, prompt_len = self._encode(item["prompt"], item["completion"])
                if len(ids) <= prompt_len:
                    continue
                input_ids = torch.tensor([ids], dtype=torch.long, device=device)
                attention = torch.ones_like(input_ids)
                step_started = time.perf_counter()
                logp = completion_logprobs(self.model, input_ids, attention, prompt_len,
                                           chunk=chunk, use_checkpoint=True)
                loss = -logp.mean()
                loss.backward()
                pending += 1
                self.stats["examples_seen"] += 1
                if pending >= accum or (epoch == epochs - 1 and pos == len(order) - 1):
                    for param in self.model.parameters():
                        if param.grad is not None:
                            param.grad.div_(pending)
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in self.model.parameters() if p.requires_grad], grad_clip)
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    pending = 0
                    self.global_step += 1
                    self.stats["steps"] += 1
                    record = {
                        "step": self.global_step,
                        "epoch": epoch,
                        "qid": item.get("qid"),
                        "loss": round(float(loss.detach()), 6),
                        "n_tokens": len(ids) - prompt_len,
                        "lr": self.scheduler.get_last_lr()[0],
                        "seconds": round(time.perf_counter() - step_started, 2),
                        "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3)
                        if torch.cuda.is_available() else None,
                    }
                    self.metrics.write(record)
                    log(f"[sft] step {self.global_step} loss={record['loss']:.4f} "
                        f"tokens={record['n_tokens']} lr={record['lr']:.2e}")
                    if save_steps and self.global_step % save_steps == 0:
                        self.save(f"checkpoint-{self.global_step}", log=log)
                    if max_steps and self.global_step >= max_steps:
                        self.metrics.close()
                        self.stats["seconds"] = round(time.perf_counter() - started, 1)
                        return self.stats
        self.metrics.close()
        self.stats["seconds"] = round(time.perf_counter() - started, 1)
        return self.stats

    def save(self, tag: str = "final", log=_log) -> str:
        path = os.path.join(self.out_dir, tag)
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        with open(os.path.join(path, "trainer_state.json"), "w", encoding="utf-8") as fh:
            json.dump({"global_step": self.global_step, "stats": self.stats}, fh, indent=2)
        log(f"[sft] saved {path}")
        return path
