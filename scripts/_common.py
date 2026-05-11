"""Shared helpers for the pretrain training script."""

import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_run_dir(base: str | Path, stage: str, task_id_len: int = 8) -> Path:
    """Build checkpoint run directory: ``{base}/{stage}/{yymmdd}_{hhmmss}_{taskid}``.

    The ClearML task id prefix is appended when a current task exists so that
    concurrent runs never collide and so logs can be cross-referenced with
    ClearML's UI.
    """
    from clearml import Task

    now = datetime.now()
    stamp = f"{now.strftime('%y%m%d')}_{now.strftime('%H%M%S')}"
    task = Task.current_task()
    if task is not None and getattr(task, "id", None):
        stamp = f"{stamp}_{task.id[:task_id_len]}"
    return Path(base) / stage / stamp


def format_ckpt_name(
    epoch: int | None,
    step: int | None,
    metrics: dict[str, float],
) -> str:
    """Build a checkpoint filename from epoch/step and a metrics dict."""
    parts: list[str] = []
    if epoch is not None:
        parts.append(f"epoch-{epoch:03d}")
    if step is not None:
        parts.append(f"step-{step}")
    for k, v in metrics.items():
        parts.append(f"{k}-{float(v):.4f}")
    return "_".join(parts) + ".pt"
