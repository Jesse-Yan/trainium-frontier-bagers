# Copyright 2026 Chengpo Yan and Runxiong Wu.
# Licensed under the Apache License, Version 2.0. See LICENSE and NOTICE.
# Based on the reference inference wrapper of the AWS Trainium Frontier Competition starter kit (Apache License 2.0).


from __future__ import annotations

import atexit
import os
import sys

import torch
import torch.distributed as dist

import prepare
import train


class ModelWrapper(torch.nn.Module):

    def __init__(self, model: torch.nn.Module, max_seq_len: int):
        super().__init__()
        self.model = model
        self.max_seq_len = max_seq_len

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids)

    def get_eval_worker(self) -> dict[str, int | bool]:
        if dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        else:
            rank = 0
            world_size = 1
        return {
            "worker_id": rank,
            "worker_count": world_size,
            "is_leader": True,
        }


def _compile_blocks(model: torch.nn.Module) -> None:
    cfg = torch._dynamo.config
    n = len(model.transformer.h)
    cfg.recompile_limit = max(cfg.recompile_limit, 64 * n)
    if hasattr(cfg, "accumulated_recompile_limit"):
        cfg.accumulated_recompile_limit = max(cfg.accumulated_recompile_limit, 256 * n)
    for block in model.transformer.h:
        block.forward = torch.compile(block.forward, backend="neuron", dynamic=False)
    model._tail = torch.compile(model._tail, backend="neuron", dynamic=False)
    atexit.register(_exit_after_clean_finish, dist.is_initialized())


def _doc_starts_scan(idx: torch.Tensor, bos: int) -> torch.Tensor:
    t = idx.shape[-1]
    pos = torch.arange(t, device=idx.device, dtype=torch.float32)
    marks = torch.where(idx == bos, pos, torch.zeros_like(pos))
    return torch.cummax(marks, dim=-1).values


def _share_host_threads() -> None:
    workers = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
    torch.set_num_threads(max(1, (os.cpu_count() or 1) // workers))


def _exit_after_clean_finish(dist_was_up: bool) -> None:
    if dist_was_up and not dist.is_initialized():
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def load_for_eval(checkpoint_path: str, device: torch.device) -> ModelWrapper:
    prepare.ensure_tokenizer(build_if_missing=False)
    model = train.load_eval_model(checkpoint_path, device)
    if device.type == "neuron":
        _share_host_threads()
        train.doc_starts = _doc_starts_scan
        _compile_blocks(model)
    max_seq_len = model.config.sequence_len
    return ModelWrapper(model, max_seq_len)

